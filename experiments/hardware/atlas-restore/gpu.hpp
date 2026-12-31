#pragma once
#include "plan.hpp"
struct Depth {
    VkImage image{};
    VkImageView view{};
    VkDeviceMemory memory{};
    VkFramebuffer fb{};
    VkImageLayout state = VK_IMAGE_LAYOUT_UNDEFINED;
};
struct Atlas79 : Device {
    static constexpr VkImageLayout src = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    static constexpr VkImageLayout dst = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    static constexpr VkImageLayout sample = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    static constexpr VkImageLayout draw = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    static constexpr VkFormat format = VK_FORMAT_D32_SFLOAT;
    static constexpr VkImageSubresourceRange sub{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    VkRenderPass pass{};
    VkPipeline drawPipe{}, checkPipe{};
    VkPipelineLayout drawLayout{}, checkLayout{};
    VkDescriptorSetLayout compareSet{};
    VkDescriptorPool pool79{};
    VkDescriptorSet descriptors{};
    Depth cache, reference, result;
    VkPhysicalDeviceMemoryProperties types{};
    VkShaderModule shader(const char *file) {
        ifstream stream(file, ios::binary | ios::ate);
        test(stream.good(), "shader missing");
        size_t len = size_t(stream.tellg());
        test(len && len % 4 == 0, "shader size");
        vector<U> code(len / 4);
        stream.seekg(0);
        stream.read((char *)code.data(), len);
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.pCode = code.data();
        ci.codeSize = len;
        VkShaderModule mod{};
        ok(vkCreateShaderModule(dev, &ci, nullptr, &mod));
        return mod;
    }
    void make(Depth &a) {
        VkImageCreateInfo im{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        im.imageType = VK_IMAGE_TYPE_2D;
        im.format = format;
        im.extent = {Z, Z, 1};
        im.mipLevels = im.arrayLayers = 1;
        im.samples = VK_SAMPLE_COUNT_1_BIT;
        im.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
        ok(vkCreateImage(dev, &im, nullptr, &a.image));
        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(dev, a.image, &req);
        U mem = 0;
        while (mem < types.memoryTypeCount &&
               (!(req.memoryTypeBits & (1u << mem)) ||
                !(types.memoryTypes[mem].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
            ++mem;
        test(mem < types.memoryTypeCount, "no device-local memory");
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = mem;
        ok(vkAllocateMemory(dev, &ai, nullptr, &a.memory));
        ok(vkBindImageMemory(dev, a.image, a.memory, 0));
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = a.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = format;
        vi.subresourceRange = sub;
        ok(vkCreateImageView(dev, &vi, nullptr, &a.view));
        VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fi.renderPass = pass;
        fi.attachmentCount = 1;
        fi.pAttachments = &a.view;
        fi.width = fi.height = Z;
        fi.layers = 1;
        ok(vkCreateFramebuffer(dev, &fi, nullptr, &a.fb));
    }
    void drawPipeline() {
        VkAttachmentDescription a{};
        a.format = format;
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a.initialLayout = a.finalLayout = draw;
        VkAttachmentReference ref{0, draw};
        VkSubpassDescription sp{};
        sp.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sp.pDepthStencilAttachment = &ref;
        VkRenderPassCreateInfo ri{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        ri.attachmentCount = ri.subpassCount = 1;
        ri.pAttachments = &a;
        ri.pSubpasses = &sp;
        ok(vkCreateRenderPass(dev, &ri, nullptr, &pass));
        VkPushConstantRange pc{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Ball)};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.pushConstantRangeCount = 1;
        li.pPushConstantRanges = &pc;
        ok(vkCreatePipelineLayout(dev, &li, nullptr, &drawLayout));
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        stage.pName = "main";
        stage.module = shader("caster.spv");
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = vp.scissorCount = 1;
        VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        ds.dynamicStateCount = 2;
        ds.pDynamicStates = dyn;
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.lineWidth = 1;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo z{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        z.depthTestEnable = z.depthWriteEnable = VK_TRUE;
        z.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendStateCreateInfo blend{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pi.stageCount = 1;
        pi.pStages = &stage;
        pi.pVertexInputState = &vi;
        pi.pInputAssemblyState = &ia;
        pi.pViewportState = &vp;
        pi.pRasterizationState = &rs;
        pi.pMultisampleState = &ms;
        pi.pDepthStencilState = &z;
        pi.pDynamicState = &ds;
        pi.pColorBlendState = &blend;
        pi.layout = drawLayout;
        pi.renderPass = pass;
        ok(vkCreateGraphicsPipelines(dev, {}, 1, &pi, nullptr, &drawPipe));
        vkDestroyShaderModule(dev, stage.module, nullptr);
    }
    void setupCompare() {
        VkDescriptorSetLayoutBinding binds[3]{};
        for (U i = 0; i < 3; i++)
            binds[i] = {i,
                        i == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                        1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        li.bindingCount = 3;
        li.pBindings = binds;
        ok(vkCreateDescriptorSetLayout(dev, &li, nullptr, &compareSet));
        VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2},
                                        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
        VkDescriptorPoolCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        di.maxSets = 1;
        di.poolSizeCount = 2;
        di.pPoolSizes = sizes;
        ok(vkCreateDescriptorPool(dev, &di, nullptr, &pool79));
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool79;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &compareSet;
        ok(vkAllocateDescriptorSets(dev, &ai, &descriptors));
        for (U i = 0; i < 3; ++i) {
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = descriptors;
            w.dstBinding = i;
            w.descriptorType = binds[i].descriptorType;
            VkDescriptorImageInfo im{{}, i ? result.view : reference.view, sample};
            VkDescriptorBufferInfo buf{bufs[0].id, 0, 4};
            w.descriptorCount = 1;
            if (i == 2)
                w.pBufferInfo = &buf;
            else
                w.pImageInfo = &im;
            vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
        }
        VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pl.setLayoutCount = 1;
        pl.pSetLayouts = &compareSet;
        ok(vkCreatePipelineLayout(dev, &pl, nullptr, &checkLayout));
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.pName = "main";
        ci.stage.module = shader("compare.spv");
        ci.layout = checkLayout;
        ok(vkCreateComputePipelines(dev, {}, 1, &ci, nullptr, &checkPipe));
        vkDestroyShaderModule(dev, ci.stage.module, nullptr);
    }
    void moveTo(Depth &a, VkImageLayout next) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = a.state;
        b.newLayout = next;
        b.image = a.image;
        b.subresourceRange = sub;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.srcAccessMask = a.state == VK_IMAGE_LAYOUT_UNDEFINED
                              ? 0
                              : VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b);
        a.state = next;
    }
    Atlas79() : Device(1, {}, 1, false, {}, false, {16, 16, 16, 16, 4ull * Z * Z, 16}) {
        U n = 0;
        ok(vkEnumeratePhysicalDevices(ins, &n, nullptr));
        vector<VkPhysicalDevice> all(n);
        ok(vkEnumeratePhysicalDevices(ins, &n, all.data()));
        for (auto gpu : all) {
            VkPhysicalDeviceProperties props;
            vkGetPhysicalDeviceProperties(gpu, &props);
            if (props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
                continue;
            vkGetPhysicalDeviceMemoryProperties(gpu, &types);
            U m = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(gpu, &m, nullptr);
            vector<VkQueueFamilyProperties> qs(m);
            vkGetPhysicalDeviceQueueFamilyProperties(gpu, &m, qs.data());
            auto it = find_if(qs.begin(), qs.end(), [](auto q) {
                return (q.queueFlags & VK_QUEUE_COMPUTE_BIT) && q.timestampValidBits;
            });
            test(it != qs.end() && (it->queueFlags & VK_QUEUE_GRAPHICS_BIT),
                 "need graphics on timestamp queue");
            break;
        }
        drawPipeline();
        make(cache);
        make(reference);
        make(result);
        setupCompare();
        for (U y = 0; y < Z; y++)
            for (U x = 0; x < Z; x++)
                static_cast<float *>(ptr)[y * Z + x] =
                    .70f + .29f * ((x * 5 + y * 7 + x / 41 + y / 37) % 1021) / 1021.f;
        start();
        moveTo(cache, dst);
        VkBufferImageCopy upload{};
        upload.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        upload.imageExtent = {Z, Z, 1};
        vkCmdCopyBufferToImage(cb, bufs[4].id, cache.image, dst, 1, &upload);
        moveTo(cache, src);
        submit();
    }
    void init(Depth &a) {
        moveTo(a, dst);
        VkImageSubresourceLayers subres{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        VkImageCopy region{subres, {}, subres, {}, {Z, Z, 1}};
        vkCmdCopyImage(cb, cache.image, src, a.image, dst, 1, &region);
        moveTo(a, sample);
    }
    void record(Depth &a, const Route &route, U t, const Batch &plan) {
        if (!plan.copies.empty()) {
            moveTo(a, dst);
            vkCmdCopyImage(cb, cache.image, src, a.image, dst, U(plan.copies.size()),
                           plan.copies.data());
        }
        moveTo(a, draw);
        VkRenderPassBeginInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        info.renderPass = pass;
        info.framebuffer = a.fb;
        info.renderArea = {{0, 0}, {Z, Z}};
        vkCmdBeginRenderPass(cb, &info, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, drawPipe);
        U n = route.f.side;
        for (U j = 0; j < route.f.faces; j++) {
            auto &s = route.state[t].casters[j];
            if (!s.count)
                continue;
            VkRect2D sc{{int(j % (Z / n) * n), int(j / (Z / n) * n)}, {n, n}};
            VkViewport vp{float(sc.offset.x), float(sc.offset.y), float(n), float(n), 0, 1};
            vkCmdSetScissor(cb, 0, 1, &sc);
            vkCmdSetViewport(cb, 0, 1, &vp);
            for (U i = 0; i < s.count; i++) {
                vkCmdPushConstants(cb, drawLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(Ball),
                                   &s.parts[i]);
                vkCmdDraw(cb, 24, 1, 0, 0);
            }
        }
        vkCmdEndRenderPass(cb);
        moveTo(a, sample);
    }
    U mismatches() {
        barrier(TR, TR, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdFillBuffer(cb, bufs[0].id, 0, 4, 0);
        barrier(TR, CS, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, checkPipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, checkLayout, 0, 1, &descriptors, 0,
                                nullptr);
        vkCmdDispatch(cb, Z / 8, Z / 8, 1);
        readback(0, 4);
        submit();
        return *static_cast<U *>(ptr);
    }
    ~Atlas79() {
        vkDestroyPipeline(dev, drawPipe, nullptr);
        vkDestroyPipeline(dev, checkPipe, nullptr);
        vkDestroyPipelineLayout(dev, drawLayout, nullptr);
        vkDestroyPipelineLayout(dev, checkLayout, nullptr);
        vkDestroyDescriptorPool(dev, pool79, nullptr);
        vkDestroyDescriptorSetLayout(dev, compareSet, nullptr);
        for (Depth *p : {&reference, &result, &cache}) {
            vkDestroyFramebuffer(dev, p->fb, nullptr);
            vkDestroyImageView(dev, p->view, nullptr);
            vkDestroyImage(dev, p->image, nullptr);
            vkFreeMemory(dev, p->memory, nullptr);
        }
        vkDestroyRenderPass(dev, pass, nullptr);
    }
};
