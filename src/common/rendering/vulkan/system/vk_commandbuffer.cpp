/*
** vk_commandbuffer.cpp
**
** Vulkan backend
**
**---------------------------------------------------------------------------
**
** Copyright 2017-2025 GZDoom Maintainers and Contributors
** Copyright 2025-2026 UZDoom Maintainers and Contributors
**
** SPDX-License-Identifier: GPL-3.0-or-later
**
**---------------------------------------------------------------------------
**
** Copyright 2016-2020 Magnus Norddahl
**
** SPDX-License-Identifier: Zlib
**
**---------------------------------------------------------------------------
**
*/

#include "vk_commandbuffer.h"
#include "vk_renderdevice.h"
#include "zvulkan/vulkanswapchain.h"
#include "zvulkan/vulkanbuilders.h"
#include "vulkan/textures/vk_framebuffer.h"
#include "vulkan/renderer/vk_renderstate.h"
#include "vulkan/renderer/vk_postprocess.h"
#include "hw_clock.h"
#include "v_video.h"

extern int rendered_commandbuffers;
int current_rendered_commandbuffers;

extern bool gpuStatActive;
extern bool keepGpuStatActive;
extern FString gpuStatOutput;

// [diag] vk_frameprofile: periodically print CPU-side frame-end costs and GPU timestamp groups to the console.
#include <chrono>
#include "c_cvars.h"
#include "printf.h"
CVAR(Bool, vk_frameprofile, false, 0)
static double fpAcquire, fpFlush, fpPresent, fpWait, fpLimit, fpWall, fpLastFrameEnd, fpLatency;
static int fpLatencyCount;
static int fpFrames;
static TMap<FString, double> fpGpu;
struct VkDiagCounters { double applies, pipelineBinds, renderPasses, alphaTest, noDepthWrite, stencil, materialBinds, bufferSetBinds, drawCalls, indirectBatches; };
VkDiagCounters vkdiag;
static double fpNow() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

VkCommandBufferManager::VkCommandBufferManager(VulkanRenderDevice* fb, int framesInFlight) : fb(fb)
{
	mCommandPool = CommandPoolBuilder()
		.QueueFamily(fb->device->GraphicsFamily)
		.DebugName("mCommandPool")
		.Create(fb->device.get());

	mSlots.resize(std::max(framesInFlight, 1));
	for (FrameSlot& slot : mSlots)
	{
		for (auto& semaphore : slot.SubmitSemaphore)
			semaphore.reset(new VulkanSemaphore(fb->device.get()));

		for (auto& fence : slot.SubmitFence)
			fence.reset(new VulkanFence(fb->device.get()));

		for (int i = 0; i < maxConcurrentSubmitCount; i++)
			slot.SubmitWaitFences[i] = slot.SubmitFence[i]->fence;

		slot.FrameDoneSemaphore.reset(new VulkanSemaphore(fb->device.get()));

		if (fb->device->GraphicsTimeQueries)
		{
			slot.TimestampQueryPool = QueryPoolBuilder()
				.QueryType(VK_QUERY_TYPE_TIMESTAMP, MaxTimestampQueries)
				.Create(fb->device.get());

			GetDrawCommands()->resetQueryPool(slot.TimestampQueryPool.get(), 0, MaxTimestampQueries);
		}
	}
}

VkCommandBufferManager::~VkCommandBufferManager()
{
}

VulkanCommandBuffer* VkCommandBufferManager::GetTransferCommands()
{
	if (!mTransferCommands)
	{
		mTransferCommands = mCommandPool->createBuffer();
		mTransferCommands->SetDebugName("VulkanRenderDevice.mTransferCommands");
		mTransferCommands->begin();
	}
	return mTransferCommands.get();
}

VulkanCommandBuffer* VkCommandBufferManager::GetDrawCommands()
{
	if (!mDrawCommands)
	{
		mDrawCommands = mCommandPool->createBuffer();
		mDrawCommands->SetDebugName("VulkanRenderDevice.mDrawCommands");
		mDrawCommands->begin();
	}
	return mDrawCommands.get();
}

void VkCommandBufferManager::BeginFrame()
{
	FrameSlot& slot = mSlots[mCurrentSlot];
	if (slot.NextTimestampQuery > 0)
	{
		GetDrawCommands()->resetQueryPool(slot.TimestampQueryPool.get(), 0, slot.NextTimestampQuery);
		slot.NextTimestampQuery = 0;
	}
	// Results not collected (e.g. pipelining was toggled) refer to queries that were just reset.
	slot.TimeElapsedQueries.clear();
	slot.GroupStack.clear();
	slot.CpuFrameStart = fpNow();
	if (vk_frameprofile) { PushGroup("frame"); mFrameGroupOpen = true; } // [diag]
}

void VkCommandBufferManager::FlushCommands(VulkanCommandBuffer** commands, size_t count, bool finish, bool lastsubmit)
{
	FrameSlot& slot = mSlots[mCurrentSlot];
	int currentIndex = slot.NextSubmit % maxConcurrentSubmitCount;

	if (slot.NextSubmit >= maxConcurrentSubmitCount)
	{
		vkWaitForFences(fb->device->device, 1, &slot.SubmitFence[currentIndex]->fence, VK_TRUE, std::numeric_limits<uint64_t>::max());
		vkResetFences(fb->device->device, 1, &slot.SubmitFence[currentIndex]->fence);
	}

	QueueSubmit submit;

	for (size_t i = 0; i < count; i++)
		submit.AddCommandBuffer(commands[i]);

	if (slot.NextSubmit > 0)
	{
		submit.AddWait(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, slot.SubmitSemaphore[(slot.NextSubmit - 1) % maxConcurrentSubmitCount].get());
	}
	else if (mPendingFrameDoneSemaphore)
	{
		// First submit after a pipelined frame end: don't let this frame's GPU work overlap the previous frame's.
		submit.AddWait(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, mPendingFrameDoneSemaphore);
		mPendingFrameDoneSemaphore = nullptr;
	}

	auto framebuffers = fb->GetFramebufferManager();
	if (finish && framebuffers->PresentImageIndex != -1)
	{
		submit.AddWait(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, framebuffers->GetImageAvailableSemaphore());
		submit.AddSignal(framebuffers->RenderFinishedSemaphores[framebuffers->PresentImageIndex].get());
	}

	if (!lastsubmit)
	{
		submit.AddSignal(slot.SubmitSemaphore[currentIndex].get());
	}
	else if (mSignalFrameDone)
	{
		submit.AddSignal(slot.FrameDoneSemaphore.get());
		mPendingFrameDoneSemaphore = slot.FrameDoneSemaphore.get();
	}

	submit.Execute(fb->device.get(), fb->device->GraphicsQueue, slot.SubmitFence[currentIndex].get());
	slot.NextSubmit++;
}

void VkCommandBufferManager::FlushCommands(bool finish, bool lastsubmit, bool uploadOnly)
{
	if (!uploadOnly)
		fb->GetRenderState()->EndRenderPass();

	if ((!uploadOnly && mDrawCommands) || mTransferCommands)
	{
		VulkanCommandBuffer* commands[2];
		size_t count = 0;

		if (mTransferCommands)
		{
			mTransferCommands->end();
			commands[count++] = mTransferCommands.get();
			TransferDeleteList->Add(std::move(mTransferCommands));
		}

		if (!uploadOnly && mDrawCommands)
		{
			mDrawCommands->end();
			commands[count++] = mDrawCommands.get();
			DrawDeleteList->Add(std::move(mDrawCommands));
		}

		FlushCommands(commands, count, finish, lastsubmit);

		current_rendered_commandbuffers += (int)count;
	}
}

void VkCommandBufferManager::WaitForSlot(int index)
{
	FrameSlot& slot = mSlots[index];
	int numWaitFences = std::min(slot.NextSubmit, (int)maxConcurrentSubmitCount);
	if (numWaitFences > 0)
	{
		vkWaitForFences(fb->device->device, numWaitFences, slot.SubmitWaitFences, VK_TRUE, std::numeric_limits<uint64_t>::max());
		vkResetFences(fb->device->device, numWaitFences, slot.SubmitWaitFences);
	}
	slot.NextSubmit = 0;
	slot.PendingDeletes.clear();
}

void VkCommandBufferManager::WaitForCommands(bool finish, bool uploadOnly)
{
	if (finish)
	{
		Finish.Reset();
		Finish.Clock();

		double t = fpNow();
		fb->GetFramebufferManager()->AcquireImage();
		if (mFrameGroupOpen) { PopGroup(); mFrameGroupOpen = false; } // [diag] end "frame"
		fpAcquire += fpNow() - t;
	}

	// Pipelined frame end: submit and present this frame, but only wait for the previous one.
	bool pipelined = finish && mSlots.size() > 1 && fb->FramePipeliningActive();

	double tf = fpNow();
	mSignalFrameDone = pipelined;
	FlushCommands(finish, true, uploadOnly);
	mSignalFrameDone = false;
	if (finish) fpFlush += fpNow() - tf;

	if (finish)
	{
		double t = fpNow();
		if (!fb->GetVSync())
			fb->FPSLimit();
		double t2 = fpNow();
		fpLimit += t2 - t;
		fb->GetFramebufferManager()->QueuePresent();
		fpPresent += fpNow() - t2;
	}

	double tw = fpNow();
	if (pipelined)
	{
		// Objects referenced by this frame stay alive until its slot is waited for, two frames from now.
		FrameSlot& finished = mSlots[mCurrentSlot];
		finished.PendingDeletes.push_back(std::move(TransferDeleteList));
		finished.PendingDeletes.push_back(std::move(DrawDeleteList));
		TransferDeleteList = std::make_unique<DeleteList>();
		DrawDeleteList = std::make_unique<DeleteList>();

		mCurrentSlot = (mCurrentSlot + 1) % (int)mSlots.size();
		WaitForSlot(mCurrentSlot); // the previous frame
		mStatsSlot = mCurrentSlot;
		fb->OnFrameSlotChanged(mCurrentSlot);
	}
	else
	{
		for (int i = 0; i < (int)mSlots.size(); i++)
			WaitForSlot(i);
		DeleteFrameObjects(uploadOnly);
		mStatsSlot = mCurrentSlot;
	}
	if (finish)
	{
		double now = fpNow();
		fpWait += now - tw;
		if (fpLastFrameEnd > 0.0) fpWall += now - fpLastFrameEnd;
		fpLastFrameEnd = now;
		fpFrames++;
	}

	if (finish)
	{
		Finish.Unclock();
		rendered_commandbuffers = current_rendered_commandbuffers;
		current_rendered_commandbuffers = 0;
	}
}

void VkCommandBufferManager::DeleteFrameObjects(bool uploadOnly)
{
	// Only called when the GPU is idle.
	for (FrameSlot& slot : mSlots)
		slot.PendingDeletes.clear();

	TransferDeleteList = std::make_unique<DeleteList>();
	if (!uploadOnly)
		DrawDeleteList = std::make_unique<DeleteList>();
}

void VkCommandBufferManager::PushGroup(const FString& name)
{
	if (!gpuStatActive)
		return;

	FrameSlot& slot = mSlots[mCurrentSlot];
	if (slot.NextTimestampQuery < MaxTimestampQueries && fb->device->GraphicsTimeQueries)
	{
		if (fb->GetRenderState()) fb->GetRenderState()->FlushDraws(); // keep queued draws ahead of the timestamp
		TimestampQuery q;
		q.name = name;
		q.startIndex = slot.NextTimestampQuery++;
		q.endIndex = 0;
		GetDrawCommands()->writeTimestamp(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, slot.TimestampQueryPool.get(), q.startIndex);
		slot.GroupStack.push_back(slot.TimeElapsedQueries.size());
		slot.TimeElapsedQueries.push_back(q);
	}
}

void VkCommandBufferManager::PopGroup()
{
	FrameSlot& slot = mSlots[mCurrentSlot];
	if (!gpuStatActive || slot.GroupStack.empty())
		return;

	TimestampQuery& q = slot.TimeElapsedQueries[slot.GroupStack.back()];
	slot.GroupStack.pop_back();

	if (slot.NextTimestampQuery < MaxTimestampQueries && fb->device->GraphicsTimeQueries)
	{
		if (fb->GetRenderState()) fb->GetRenderState()->FlushDraws(); // keep queued draws ahead of the timestamp
		q.endIndex = slot.NextTimestampQuery++;
		GetDrawCommands()->writeTimestamp(VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, slot.TimestampQueryPool.get(), q.endIndex);
	}
}

void VkCommandBufferManager::UpdateGpuStats()
{
	// With pipelining these are the previous frame's timings (the slot that was just waited for).
	FrameSlot& slot = mSlots[mStatsSlot];

	uint64_t timestamps[MaxTimestampQueries];
	if (slot.NextTimestampQuery > 0)
		slot.TimestampQueryPool->getResults(0, slot.NextTimestampQuery, sizeof(uint64_t) * slot.NextTimestampQuery, timestamps, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);

	double timestampPeriod = fb->device->PhysicalDevice.Properties.Properties.limits.timestampPeriod;

	// [diag] latency = start of the frame's CPU work (BeginFrame) -> GPU finished the frame (end of the "frame"
	// group, after the present copy), both on the CPU clock via VK_EXT_calibrated_timestamps.
	if (vk_frameprofile && slot.NextTimestampQuery > 0 && fb->device->SupportsExtension(VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME) && vkGetCalibratedTimestampsEXT)
	{
		for (auto& q : slot.TimeElapsedQueries)
		{
			if (q.name.Compare("frame") != 0 || q.endIndex <= q.startIndex)
				continue;
			VkCalibratedTimestampInfoEXT info = { VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT };
			info.timeDomain = VK_TIME_DOMAIN_DEVICE_EXT;
			uint64_t gpuNow = 0, deviation = 0;
			double before = fpNow();
			if (vkGetCalibratedTimestampsEXT(fb->device->device, 1, &info, &gpuNow, &deviation) == VK_SUCCESS)
			{
				double cpuNow = (before + fpNow()) * 0.5;
				double gpuEnd = cpuNow - (double)(int64_t)(gpuNow - timestamps[q.endIndex]) * timestampPeriod / 1000000.0;
				double latency = gpuEnd - slot.CpuFrameStart;
				if (latency > 0.0 && latency < 1000.0)
				{
					fpLatency += latency;
					fpLatencyCount++;
				}
			}
			break;
		}
	}

	gpuStatOutput = "";
	for (auto& q : slot.TimeElapsedQueries)
	{
		if (q.endIndex <= q.startIndex)
			continue;

		int64_t timeElapsed = max(static_cast<int64_t>(timestamps[q.endIndex] - timestamps[q.startIndex]), (int64_t)0);
		double timeNS = timeElapsed * timestampPeriod;
		if (timeNS > 1e9) // garbage from a query pool reset mid-frame (e.g. screenshots)
			continue;

		FString out;
		out.Format("%s=%04.2f ms\n", q.name.GetChars(), timeNS / 1000000.0f);
		gpuStatOutput += out;
		if (vk_frameprofile) // [diag]
		{
			double* sum = fpGpu.CheckKey(q.name);
			if (sum) *sum += timeNS / 1000000.0;
			else fpGpu.Insert(q.name, timeNS / 1000000.0);
		}
	}
	slot.TimeElapsedQueries.clear();
	slot.GroupStack.clear();

	if (vk_frameprofile) keepGpuStatActive = true; // [diag] keep timestamps on
	gpuStatActive = keepGpuStatActive;
	keepGpuStatActive = false;

	if (vk_frameprofile && fpFrames >= 100) // [diag] report averages every 100 frames
	{
		double n = fpFrames;
		FString g;
		TMap<FString, double>::Iterator it(fpGpu);
		TMap<FString, double>::Pair* pair;
		while (it.NextPair(pair)) g.AppendFormat(" %s=%.2f", pair->Key.GetChars(), pair->Value / n);
		Printf("[vk_frameprofile] %s frame=%.2f ms (%.1f fps) latency=%.2f ms CPU ms: acquire=%.2f submit=%.2f fpslimit=%.2f present=%.2f fencewait=%.2f | GPU ms:%s\n",
			fb->FramePipeliningActive() ? "pipelined" : "serial", fpWall / n, 1000.0 * n / fpWall, fpLatencyCount ? fpLatency / fpLatencyCount : 0.0,
			fpAcquire / n, fpFlush / n, fpLimit / n, fpPresent / n, fpWait / n, g.GetChars());
		Printf("[vk_frameprofile] per frame: applies(draws)=%.0f pipelineBinds=%.0f renderPasses=%.0f alphaTest=%.0f noDepthWrite=%.0f stencil=%.0f materialBinds=%.0f bufferSetBinds=%.0f drawCalls=%.0f indirectBatches=%.0f\n",
			vkdiag.applies / n, vkdiag.pipelineBinds / n, vkdiag.renderPasses / n, vkdiag.alphaTest / n, vkdiag.noDepthWrite / n, vkdiag.stencil / n, vkdiag.materialBinds / n, vkdiag.bufferSetBinds / n,
			vkdiag.drawCalls / n, vkdiag.indirectBatches / n);
		vkdiag = {};
		fpAcquire = fpFlush = fpPresent = fpWait = fpLimit = fpWall = fpLatency = 0; fpFrames = fpLatencyCount = 0; fpGpu.Clear();
	}
}
