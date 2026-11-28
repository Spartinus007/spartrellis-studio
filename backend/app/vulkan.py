"""Discover physical Vulkan GPUs using the Windows Vulkan loader."""
from __future__ import annotations

import ctypes
import os


class _ApplicationInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p),
        ("pApplicationName", ctypes.c_char_p), ("applicationVersion", ctypes.c_uint32),
        ("pEngineName", ctypes.c_char_p), ("engineVersion", ctypes.c_uint32),
        ("apiVersion", ctypes.c_uint32),
    ]


class _InstanceCreateInfo(ctypes.Structure):
    _fields_ = [
        ("sType", ctypes.c_uint32), ("pNext", ctypes.c_void_p), ("flags", ctypes.c_uint32),
        ("pApplicationInfo", ctypes.POINTER(_ApplicationInfo)),
        ("enabledLayerCount", ctypes.c_uint32), ("ppEnabledLayerNames", ctypes.c_void_p),
        ("enabledExtensionCount", ctypes.c_uint32), ("ppEnabledExtensionNames", ctypes.c_void_p),
    ]


class _PhysicalDevicePropertiesPrefix(ctypes.Structure):
    _fields_ = [
        ("apiVersion", ctypes.c_uint32), ("driverVersion", ctypes.c_uint32),
        ("vendorID", ctypes.c_uint32), ("deviceID", ctypes.c_uint32),
        ("deviceType", ctypes.c_uint32), ("deviceName", ctypes.c_char * 256),
    ]


def discover_gpu() -> tuple[str | None, str | None]:
    """Return a physical GPU name or an explanation if Vulkan cannot be probed."""
    device, diagnostic = discover_gpu_device()
    return (device[1] if device else None), diagnostic


def discover_gpu_device() -> tuple[tuple[int, str] | None, str | None]:
    """Return the preferred physical-device index and name."""
    if os.name != "nt":
        return None, "Vulkan GPU discovery is currently supported on Windows only."
    try:
        loader = ctypes.WinDLL("vulkan-1.dll")
    except OSError:
        return None, "Vulkan loader not found; install a current Vulkan-capable GPU driver."

    loader.vkCreateInstance.argtypes = [ctypes.POINTER(_InstanceCreateInfo), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    loader.vkCreateInstance.restype = ctypes.c_int32
    loader.vkEnumeratePhysicalDevices.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_void_p)]
    loader.vkEnumeratePhysicalDevices.restype = ctypes.c_int32
    loader.vkGetPhysicalDeviceProperties.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    loader.vkDestroyInstance.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    app_info = _ApplicationInfo(0, None, b"Spartrellis Studio", 0, None, 0, 1 << 22)
    create_info = _InstanceCreateInfo(1, None, 0, ctypes.pointer(app_info), 0, None, 0, None)
    instance = ctypes.c_void_p()
    result = loader.vkCreateInstance(ctypes.byref(create_info), None, ctypes.byref(instance))
    if result != 0:
        return None, f"Vulkan instance creation failed (VkResult {result})."
    try:
        count = ctypes.c_uint32()
        result = loader.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), None)
        if result != 0:
            return None, f"Vulkan device enumeration failed (VkResult {result})."
        if not count.value:
            return None, "No Vulkan physical devices were found."
        devices = (ctypes.c_void_p * count.value)()
        result = loader.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), devices)
        if result != 0:
            return None, f"Vulkan device enumeration failed (VkResult {result})."
        found = []
        for index, device in enumerate(devices[:count.value]):
            # The Vulkan driver writes the full VkPhysicalDeviceProperties struct.
            properties_buffer = ctypes.create_string_buffer(4096)
            loader.vkGetPhysicalDeviceProperties(device, properties_buffer)
            properties = _PhysicalDevicePropertiesPrefix.from_buffer(properties_buffer)
            if properties.deviceType in (1, 2):
                found.append((properties.deviceType, index, properties.deviceName.decode("utf-8", errors="replace")))
        if not found:
            return None, "No integrated or discrete Vulkan GPU was found."
        _, index, name = max(found, key=lambda item: item[0])
        return (index, name), None
    finally:
        loader.vkDestroyInstance(instance, None)
