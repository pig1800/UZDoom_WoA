/*
** vk_framebuffer.cpp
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

#include <zvulkan/vulkanobjects.h>
#include <zvulkan/vulkandevice.h>
#include <zvulkan/vulkanbuilders.h>
#include <zvulkan/vulkanswapchain.h>
#include "vulkan/system/vk_renderdevice.h"
#include "vulkan/system/vk_commandbuffer.h"
#include "vulkan/renderer/vk_postprocess.h"
#include "vk_framebuffer.h"

CVAR(Bool, vk_hdr, false, CVAR_ARCHIVE | CVAR_GLOBALCONFIG);
CVAR(Bool, vk_exclusivefullscreen, false, CVAR_ARCHIVE | CVAR_GLOBALCONFIG);
CVAR(Int, vk_diag_skipacquire, 0, 0) // [diag]

VkFramebufferManager::VkFramebufferManager(VulkanRenderDevice* fb) : fb(fb)
{
	SwapChain = VulkanSwapChainBuilder()
		.Create(fb->device.get());

	for (auto& semaphore : SwapChainImageAvailableSemaphores)
	{
		semaphore = SemaphoreBuilder()
			.DebugName("SwapChainImageAvailableSemaphore")
			.Create(fb->device.get());
	}
}

VulkanSemaphore* VkFramebufferManager::GetImageAvailableSemaphore()
{
	return SwapChainImageAvailableSemaphores[fb->GetCommands()->CurrentSlot() % 2].get();
}

VkFramebufferManager::~VkFramebufferManager()
{
}

void VkFramebufferManager::AcquireImage()
{
	bool exclusiveFullscreen = fb->IsFullscreen() && vk_exclusivefullscreen;
	auto commands = fb->GetCommands();
	if (SwapChain->Lost() || fb->GetClientWidth() != CurrentWidth || fb->GetClientHeight() != CurrentHeight || fb->GetVSync() != CurrentVSync || CurrentHdr != vk_hdr || CurrentExclusiveFullscreen != exclusiveFullscreen)
	{
		commands->LogEvent("recreate", fb->GetClientWidth(), fb->GetClientHeight());

		// With frame pipelining the previous frame may still be rendering into a swapchain image, and its present
		// may still be waiting for a RenderFinishedSemaphore. Let the GPU finish before destroying any of that.
		if (commands->FramesInFlight() > 1)
			vkDeviceWaitIdle(fb->device->device);

		Framebuffers.clear();

		CurrentWidth = fb->GetClientWidth();
		CurrentHeight = fb->GetClientHeight();
		CurrentVSync = fb->GetVSync();
		CurrentHdr = vk_hdr;
		CurrentExclusiveFullscreen = exclusiveFullscreen;

		SwapChain->Create(CurrentWidth, CurrentHeight, CurrentVSync ? 2 : 3, CurrentVSync, CurrentHdr, CurrentExclusiveFullscreen);

		RenderFinishedSemaphores.clear();
		for (int i = 0; i < SwapChain->ImageCount(); i++)
		{
			RenderFinishedSemaphores.push_back(SemaphoreBuilder()
				.DebugName("RenderFinishedSemaphore")
				.Create(fb->device.get()));
		}
	}

	static int skipCounter = 0; // [diag] vk_diag_skipacquire: behave as if no image could be acquired every Nth frame
	if (vk_diag_skipacquire > 0 && ++skipCounter % *vk_diag_skipacquire == 0)
	{
		PresentImageIndex = -1;
		commands->LogEvent("skipacq");
		return;
	}

	PresentImageIndex = SwapChain->AcquireImage(GetImageAvailableSemaphore(), commands->GetAcquireFence());
	commands->SetAcquireFenceUsed(PresentImageIndex != -1);
	commands->LogEvent("acquire", PresentImageIndex, (int)SwapChain->Lost());
	if (PresentImageIndex != -1)
	{
		fb->GetCommands()->PushGroup("presentcopy"); // [diag] vk_frameprofile
		fb->GetPostprocess()->DrawPresentTexture(fb->mOutputLetterbox, true, false);
		fb->GetCommands()->PopGroup();
	}
}

void VkFramebufferManager::QueuePresent()
{
	if (PresentImageIndex != -1)
	{
		SwapChain->QueuePresent(PresentImageIndex, RenderFinishedSemaphores[PresentImageIndex].get());
		fb->GetCommands()->LogEvent("present", PresentImageIndex, (int)SwapChain->Lost());
	}
}
