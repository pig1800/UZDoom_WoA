/*
** vk_commandbuffer.h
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

#pragma once

#include <zvulkan/vulkandevice.h>
#include <zvulkan/vulkanobjects.h>
#include "zstring.h"

class VulkanRenderDevice;

class VkCommandBufferManager
{
public:
	VkCommandBufferManager(VulkanRenderDevice* fb, int framesInFlight);
	~VkCommandBufferManager();

	// Frame pipelining: with 2 frame slots the CPU records frame N+1 while the GPU still renders frame N.
	// At the end of a frame only the previous frame is waited for, so at most one frame is in flight on top
	// of the one being recorded (no more than one frame of added input latency).
	int FramesInFlight() const { return (int)mSlots.size(); }
	int CurrentSlot() const { return mCurrentSlot; }

	void BeginFrame();

	VulkanCommandBuffer* GetTransferCommands();
	VulkanCommandBuffer* GetDrawCommands();

	void FlushCommands(bool finish, bool lastsubmit = false, bool uploadOnly = false);

	void WaitForCommands(bool finish) { WaitForCommands(finish, false); }
	void WaitForCommands(bool finish, bool uploadOnly);

	void PushGroup(const FString& name);
	void PopGroup();
	void UpdateGpuStats();

	// Hang watchdog (vk_hangwatch): fence waits time out, report what the GPU is stuck on, then keep waiting.
	VulkanFence* GetAcquireFence();
	void SetAcquireFenceUsed(bool used);
	void LogEvent(const char* what, int a = 0, int b = 0);

	class DeleteList
	{
	public:
		std::vector<std::unique_ptr<VulkanBuffer>> Buffers;
		std::vector<std::unique_ptr<VulkanSampler>> Samplers;
		std::vector<std::unique_ptr<VulkanImage>> Images;
		std::vector<std::unique_ptr<VulkanImageView>> ImageViews;
		std::vector<std::unique_ptr<VulkanFramebuffer>> Framebuffers;
		std::vector<std::unique_ptr<VulkanAccelerationStructure>> AccelStructs;
		std::vector<std::unique_ptr<VulkanDescriptorPool>> DescriptorPools;
		std::vector<std::unique_ptr<VulkanDescriptorSet>> Descriptors;
		std::vector<std::unique_ptr<VulkanShader>> Shaders;
		std::vector<std::unique_ptr<VulkanCommandBuffer>> CommandBuffers;
		size_t TotalSize = 0;

		void Add(std::unique_ptr<VulkanBuffer> obj) { if (obj) { TotalSize += obj->size; Buffers.push_back(std::move(obj)); } }
		void Add(std::unique_ptr<VulkanSampler> obj) { if (obj) { Samplers.push_back(std::move(obj)); } }
		void Add(std::unique_ptr<VulkanImage> obj) { if (obj) { Images.push_back(std::move(obj)); } }
		void Add(std::unique_ptr<VulkanImageView> obj) { if (obj) { ImageViews.push_back(std::move(obj)); } }
		void Add(std::unique_ptr<VulkanFramebuffer> obj) { if (obj) { Framebuffers.push_back(std::move(obj)); } }
		void Add(std::unique_ptr<VulkanAccelerationStructure> obj) { if (obj) { AccelStructs.push_back(std::move(obj)); } }
		void Add(std::unique_ptr<VulkanDescriptorPool> obj) { if (obj) { DescriptorPools.push_back(std::move(obj)); } }
		void Add(std::unique_ptr<VulkanDescriptorSet> obj) { if (obj) { Descriptors.push_back(std::move(obj)); } }
		void Add(std::unique_ptr<VulkanCommandBuffer> obj) { if (obj) { CommandBuffers.push_back(std::move(obj)); } }
		void Add(std::unique_ptr<VulkanShader> obj) { if (obj) { Shaders.push_back(std::move(obj)); } }
	};

	std::unique_ptr<DeleteList> TransferDeleteList = std::make_unique<DeleteList>();
	std::unique_ptr<DeleteList> DrawDeleteList = std::make_unique<DeleteList>();

	void DeleteFrameObjects(bool uploadOnly = false);

private:
	void FlushCommands(VulkanCommandBuffer** commands, size_t count, bool finish, bool lastsubmit);
	void WaitForSlot(int slot);
	void WaitFences(uint32_t count, const VkFence* fences, const char* what, int slot);
	void ReportHang(const char* what, int slot, double waitedMs, bool final);

	VulkanRenderDevice* fb = nullptr;

	std::unique_ptr<VulkanCommandPool> mCommandPool;

	std::unique_ptr<VulkanCommandBuffer> mTransferCommands;
	std::unique_ptr<VulkanCommandBuffer> mDrawCommands;

	enum { maxConcurrentSubmitCount = 8 };
	bool mFrameGroupOpen = false; // [diag] vk_frameprofile

	struct TimestampQuery
	{
		FString name;
		uint32_t startIndex;
		uint32_t endIndex;
	};

	enum { MaxTimestampQueries = 100 };

	struct FrameSlot
	{
		std::unique_ptr<VulkanSemaphore> SubmitSemaphore[maxConcurrentSubmitCount];
		std::unique_ptr<VulkanFence> SubmitFence[maxConcurrentSubmitCount];
		VkFence SubmitWaitFences[maxConcurrentSubmitCount];
		int NextSubmit = 0;

		// Signalled by the last submit of the frame recorded in this slot. The next frame's first submit waits
		// on it, so the GPU never overlaps two frames (only the CPU runs ahead).
		std::unique_ptr<VulkanSemaphore> FrameDoneSemaphore;

		// Objects the GPU may still be using until this slot's fences signal.
		std::vector<std::unique_ptr<DeleteList>> PendingDeletes;

		std::unique_ptr<VulkanQueryPool> TimestampQueryPool;
		int NextTimestampQuery = 0;
		double CpuFrameStart = 0.0; // [diag] vk_frameprofile latency
		std::vector<size_t> GroupStack;
		std::vector<TimestampQuery> TimeElapsedQueries;

		// [hangwatch] Signalled together with the image-available semaphore, so a stuck frame shows whether
		// the presentation engine ever released the swapchain image.
		std::unique_ptr<VulkanFence> AcquireFence;
		bool AcquireFenceUsed = false;
		uint64_t FrameNumber = 0;
		int PresentSubmit = -1; // index of the submit that waits for the swapchain image
	};

	std::vector<FrameSlot> mSlots;
	int mCurrentSlot = 0;
	int mStatsSlot = 0;
	bool mSignalFrameDone = false;
	VulkanSemaphore* mPendingFrameDoneSemaphore = nullptr;

	struct HangEvent { uint64_t frame; double time; const char* what; int a, b; };
	enum { NumHangEvents = 48 };
	HangEvent mEvents[NumHangEvents] = {};
	unsigned mEventPos = 0;
	uint64_t mFrameNumber = 0;
};
