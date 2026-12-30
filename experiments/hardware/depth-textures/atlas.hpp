#pragma once
#include "../shadow-reuse/device.hpp"

// Set zero keeps the buffer harness. Set one holds the depth image plus a
// comparison sampler and a regular sampler used to gather the depth bounds.
struct Atlas : Device {
    static constexpr U width = 2048, pixels = width * width, tiles = pixels / 64;
    static constexpr U total = N * 8;
    static constexpr VkFormat format = VK_FORMAT_D32_SFLOAT;
    VkImage image{};
    VkImageView view{};
    VkDeviceMemory imageMemory{};
    VkDescriptorSetLayout textures{};
    VkDescriptorSet texSet{};
    VkDescriptorPool texPool{};
    VkSampler samplers[2]{};
    VkPipelineLayout full{};
    VkImageSubresourceRange sub{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    bool uploaded = false;

    Atlas(const vector<string> &kernels, bool stats, bool frameConstants = false,
          bool attachment = false)
        : Device(1, {}, 1, stats, {}, false,
                 {16 * total, 8 * tiles, 8 * tiles, 4 * total,
                  4 * pixels + 16 * total, 4}) {
        U count = 0;
        ok(vkEnumeratePhysicalDevices(ins, &count, nullptr));
        vector<VkPhysicalDevice> gpus(count);
        ok(vkEnumeratePhysicalDevices(ins, &count, gpus.data()));
        VkPhysicalDevice gpu = {};
        for (auto candidate : gpus) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(candidate, &p);
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                gpu = candidate;
                break;
            }
        }
        test(gpu != VK_NULL_HANDLE, "Missing GPU");
        VkFormatProperties fmt;
        vkGetPhysicalDeviceFormatProperties(gpu, format, &fmt);
        U needed = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT |
                   VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
        test((fmt.optimalTilingFeatures & needed) == needed, "D32 filtering unavailable");
        cerr << "subtexel bits " << prop.limits.subTexelPrecisionBits << "\n";
        VkImageCreateInfo ic{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        ic.imageType = VK_IMAGE_TYPE_2D;
        ic.format = format;
        ic.extent = {width, width, 1};
        ic.mipLevels = ic.arrayLayers = 1;
        ic.samples = VK_SAMPLE_COUNT_1_BIT;
        ic.tiling = VK_IMAGE_TILING_OPTIMAL;
        ic.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if (attachment) {
            test(fmt.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT,
                 "D32 depth attachment unavailable");
            ic.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        }
        ok(vkCreateImage(dev, &ic, nullptr, &image));
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(gpu, &mp);
        VkMemoryRequirements mr;
        vkGetImageMemoryRequirements(dev, image, &mr);
        U type = 0;
        while (type < mp.memoryTypeCount &&
               (!(mr.memoryTypeBits & (1u << type)) ||
                !(mp.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
            ++type;
        test(type < mp.memoryTypeCount, "Depth image allocation");
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = mr.size;
        ai.memoryTypeIndex = type;
        ok(vkAllocateMemory(dev, &ai, nullptr, &imageMemory));
        ok(vkBindImageMemory(dev, image, imageMemory, 0));
        cerr << "image allocation " << mr.size << " bytes\n";
        VkImageViewCreateInfo vc{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vc.image = image;
        vc.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vc.format = format;
        vc.subresourceRange = sub;
        ok(vkCreateImageView(dev, &vc, nullptr, &view));

        for (U j = 0; j < 2; ++j) {
            VkSamplerCreateInfo sc{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
            sc.magFilter = sc.minFilter = j == 0 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
            sc.addressModeU = sc.addressModeV = sc.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sc.compareEnable = j == 0;
            sc.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
            ok(vkCreateSampler(dev, &sc, nullptr, &samplers[j]));
        }
        constexpr auto tex = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, smp = VK_DESCRIPTOR_TYPE_SAMPLER;
        VkDescriptorSetLayoutBinding bindings[3]{};
        for (U j = 0; j < 3; j++)
            bindings[j] = {j, j == 0 ? tex : smp, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo lc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        lc.bindingCount = 3;
        lc.pBindings = bindings;
        ok(vkCreateDescriptorSetLayout(dev, &lc, nullptr, &textures));
        VkDescriptorPoolSize sizes[] = {{tex, 1}, {smp, 2}};
        VkDescriptorPoolCreateInfo pc{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pc.maxSets = 1;
        pc.poolSizeCount = 2;
        pc.pPoolSizes = sizes;
        ok(vkCreateDescriptorPool(dev, &pc, nullptr, &texPool));
        VkDescriptorSetAllocateInfo sa{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        sa.descriptorPool = texPool;
        sa.descriptorSetCount = 1;
        sa.pSetLayouts = &textures;
        ok(vkAllocateDescriptorSets(dev, &sa, &texSet));
        for (U j = 0; j < 3; ++j) {
            VkDescriptorImageInfo desc{};
            if (j == 0) {
                desc.imageView = view;
                desc.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            } else
                desc.sampler = samplers[j - 1];
            VkWriteDescriptorSet wr{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            wr.dstSet = texSet;
            wr.dstBinding = j;
            wr.descriptorCount = 1;
            wr.descriptorType = j == 0 ? tex : smp;
            wr.pImageInfo = &desc;
            vkUpdateDescriptorSets(dev, 1, &wr, 0, nullptr);
        }
        VkDescriptorSetLayout layouts[] = {sl, textures};
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 2;
        pl.pSetLayouts = layouts;
        VkPushConstantRange frame{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(U)};
        if (attachment)
            frame.stageFlags |= VK_SHADER_STAGE_FRAGMENT_BIT;
        if (frameConstants) {
            pl.pushConstantRangeCount = 1;
            pl.pPushConstantRanges = &frame;
        }
        ok(vkCreatePipelineLayout(dev, &pl, nullptr, &full));
        VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR feature{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        bool capture = stats && enableStats(gpu, di, feature);
        for (const auto &file : kernels) {
            ifstream in(file + ".spv", ios::binary | ios::ate);
            test(in.good(), "Missing SPIR-V");
            size_t len = size_t(in.tellg());
            test(len % 4 == 0 && len, "Invalid SPIR-V length");
            vector<U> code(len / 4);
            in.seekg(0);
            in.read((char *)code.data(), len);
            VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mi.codeSize = len;
            mi.pCode = code.data();
            VkShaderModule shader;
            ok(vkCreateShaderModule(dev, &mi, nullptr, &shader));
            VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            if (capture)
                ci.flags = VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
            ci.layout = full;
            ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            ci.stage.module = shader;
            ci.stage.pName = "main";
            VkPipeline p;
            ok(vkCreateComputePipelines(dev, {}, 1, &ci, nullptr, &p));
            test(pipelines.emplace(file, p).second, "Duplicate name");
            if (capture)
                inspect(dev, p, file.c_str());
            vkDestroyShaderModule(dev, shader, nullptr);
        }
    }

    void stage(const vector<float> &z, const void *queries) {
        test(z.size() == pixels, "Image shape");
        start();
        memcpy(ptr, z.data(), pixels * 4);
        upload(0, pixels, queries, 4 * total);
        VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        ib.oldLayout = uploaded ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = image;
        ib.subresourceRange = sub;
        ib.srcAccessMask = uploaded ? VK_ACCESS_SHADER_READ_BIT : 0;
        ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, uploaded ? CS : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, TR, 0,
                             0, nullptr, 0, nullptr, 1, &ib);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        copy.imageExtent = {width, width, 1};
        vkCmdCopyBufferToImage(cb, bufs[4].id, image, ib.newLayout, 1, &copy);
        ib.oldLayout = ib.newLayout;
        ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, TR, CS, 0, 0, nullptr, 0, nullptr, 1, &ib);
        barrier(TR, CS, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        submit();
        uploaded = true;
    }

    void bindAll() {
        VkDescriptorSet both[] = {sets[0], texSet};
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, full, 0, 2, both, 0, nullptr);
    }
    void runShader(const string &name, U n) {
        test(n % 128 == 0, "Grid size");
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.at(name));
        vkCmdDispatch(cb, n / 128, 1, 1);
    }
    ~Atlas() {
        vkDestroyPipelineLayout(dev, full, nullptr);
        vkDestroyDescriptorPool(dev, texPool, nullptr);
        vkDestroyDescriptorSetLayout(dev, textures, nullptr);
        for (auto s : samplers)
            vkDestroySampler(dev, s, nullptr);
        vkDestroyImageView(dev, view, nullptr);
        vkDestroyImage(dev, image, nullptr);
        vkFreeMemory(dev, imageMemory, nullptr);
    }
};
