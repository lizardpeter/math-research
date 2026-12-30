#pragma once
#include "packets.hpp"

bool enableStats(VkPhysicalDevice gpu, VkDeviceCreateInfo &di,
                 VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR &feature) {
    U n = 0;
    ok(vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, nullptr));
    vector<VkExtensionProperties> all(n);
    ok(vkEnumerateDeviceExtensionProperties(gpu, nullptr, &n, all.data()));
    static const char *name = VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME;
    for (auto &p : all)
        if (!strcmp(p.extensionName, name)) {
            VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            features.pNext = &feature;
            vkGetPhysicalDeviceFeatures2(gpu, &features);
            if (!feature.pipelineExecutableInfo)
                return false;
            di.enabledExtensionCount = 1;
            di.ppEnabledExtensionNames = &name;
            di.pNext = &feature;
            return true;
        }
    return false;
}
void inspect(VkDevice dev, VkPipeline pipeline, const char *name) {
    auto describe = (PFN_vkGetPipelineExecutablePropertiesKHR)vkGetDeviceProcAddr(
        dev, "vkGetPipelineExecutablePropertiesKHR");
    auto query = (PFN_vkGetPipelineExecutableStatisticsKHR)vkGetDeviceProcAddr(
        dev, "vkGetPipelineExecutableStatisticsKHR");
    test(describe && query, "Statistics unavailable");
    VkPipelineInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
    info.pipeline = pipeline;
    U n = 0;
    ok(describe(dev, &info, &n, nullptr));
    vector<VkPipelineExecutablePropertiesKHR> props(
        n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    ok(describe(dev, &info, &n, props.data()));
    for (U i = 0; i < n; i++) {
        VkPipelineExecutableInfoKHR exe{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        exe.pipeline = pipeline;
        exe.executableIndex = i;
        U count = 0;
        ok(query(dev, &exe, &count, nullptr));
        vector<VkPipelineExecutableStatisticKHR> stats(
            count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        ok(query(dev, &exe, &count, stats.data()));
        for (auto &s : stats) {
            cout << name << "," << i << "," << quoted(s.name) << ",";
            switch (s.format) {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                cout << s.value.u64;
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                cout << s.value.i64;
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
                cout << s.value.f64;
                break;
            default:
                cout << s.value.b32;
            }
            cout << "\n";
        }
    }
}
