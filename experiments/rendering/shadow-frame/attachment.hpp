#pragma once

// Draw the very same procedural light depth straight into the sampled D32
// image. This is a depth-only full-screen triangle without vertex buffers.
struct Attachment {
    Atlas &g;
    VkRenderPass pass{};
    VkPipeline pipe{};
    VkFramebuffer fb{};
    explicit Attachment(Atlas &a) : g(a) {
        U n = 0;
        ok(vkEnumeratePhysicalDevices(g.ins, &n, nullptr));
        vector<VkPhysicalDevice> list(n);
        ok(vkEnumeratePhysicalDevices(g.ins, &n, list.data()));
        for (auto device : list) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(device, &p);
            if (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
                continue;
            U count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
            vector<VkQueueFamilyProperties> families(count);
            vkGetPhysicalDeviceQueueFamilyProperties(device, &count, families.data());
            auto family = find_if(families.begin(), families.end(), [](auto q) {
                return (q.queueFlags & VK_QUEUE_COMPUTE_BIT) && q.timestampValidBits;
            });
            test(family != families.end() && (family->queueFlags & VK_QUEUE_GRAPHICS_BIT),
                 "graphics queue");
            VkPhysicalDeviceSubgroupProperties sub{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
            VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            props.pNext = &sub;
            vkGetPhysicalDeviceProperties2(device, &props);
            test(sub.supportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT, "ballot support");
            break;
        }
        VkAttachmentDescription depth{};
        depth.format = Atlas::format;
        depth.samples = VK_SAMPLE_COUNT_1_BIT;
        depth.loadOp = depth.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        depth.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        depth.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        depth.finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.pDepthStencilAttachment = &ref;
        constexpr U tests =
            VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        VkSubpassDependency deps[] = {
            {VK_SUBPASS_EXTERNAL, 0, Atlas::CS, tests, VK_ACCESS_SHADER_READ_BIT,
             VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, 0},
            {0, VK_SUBPASS_EXTERNAL, tests, Atlas::CS, VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
             VK_ACCESS_SHADER_READ_BIT, 0}};
        VkRenderPassCreateInfo ri{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        ri.attachmentCount = ri.subpassCount = 1;
        ri.pAttachments = &depth;
        ri.pSubpasses = &subpass;
        ri.dependencyCount = 2;
        ri.pDependencies = deps;
        ok(vkCreateRenderPass(g.dev, &ri, nullptr, &pass));
        VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fi.renderPass = pass;
        fi.attachmentCount = fi.layers = 1;
        fi.pAttachments = &g.view;
        fi.width = fi.height = Z;
        ok(vkCreateFramebuffer(g.dev, &fi, nullptr, &fb));
        VkPipelineShaderStageCreateInfo stages[2]{};
        for (int i = 0; i < 2; i++) {
            ifstream f(i ? "caster.spv" : "vertex.spv", ios::binary | ios::ate);
            test(f.good(), "missing graphics module");
            size_t bytes = size_t(f.tellg());
            test(bytes && bytes % 4 == 0, "bad module length");
            vector<U> words(bytes / 4);
            f.seekg(0);
            f.read(reinterpret_cast<char *>(words.data()), bytes);
            VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            mi.codeSize = bytes;
            mi.pCode = words.data();
            ok(vkCreateShaderModule(g.dev, &mi, nullptr, &stages[i].module));
            stages[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[i].stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT;
            stages[i].pName = "main";
        }
        VkPipelineVertexInputStateCreateInfo vi{
            VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkViewport vp{0, 0, float(Z), float(Z), 0, 1};
        VkRect2D rect{{0, 0}, {Z, Z}};
        VkPipelineViewportStateCreateInfo vs{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vs.viewportCount = vs.scissorCount = 1;
        vs.pViewports = &vp;
        vs.pScissors = &rect;
        VkPipelineRasterizationStateCreateInfo rs{
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1;
        VkPipelineMultisampleStateCreateInfo ms{
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo ds{
            VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        ds.depthTestEnable = ds.depthWriteEnable = VK_TRUE;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        VkPipelineColorBlendStateCreateInfo blend{
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        VkGraphicsPipelineCreateInfo pi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pi.stageCount = 2;
        pi.pStages = stages;
        pi.pVertexInputState = &vi;
        pi.pInputAssemblyState = &ia;
        pi.pViewportState = &vs;
        pi.pRasterizationState = &rs;
        pi.pMultisampleState = &ms;
        pi.pDepthStencilState = &ds;
        pi.pColorBlendState = &blend;
        pi.layout = g.full;
        pi.renderPass = pass;
        ok(vkCreateGraphicsPipelines(g.dev, {}, 1, &pi, nullptr, &pipe));
        for (auto &stage : stages)
            vkDestroyShaderModule(g.dev, stage.module, nullptr);
    }
    void draw() {
        VkRenderPassBeginInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        info.renderPass = pass;
        info.framebuffer = fb;
        info.renderArea.extent = {Z, Z};
        vkCmdBeginRenderPass(g.cb, &info, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdBindPipeline(g.cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
        vkCmdDraw(g.cb, 3, 1, 0, 0);
        vkCmdEndRenderPass(g.cb);
        g.uploaded = true;
    }
    ~Attachment() {
        vkDestroyPipeline(g.dev, pipe, nullptr);
        vkDestroyFramebuffer(g.dev, fb, nullptr);
        vkDestroyRenderPass(g.dev, pass, nullptr);
    }
};

bool certified(int scene, int t) {
    if (scene == 1)
        return false;
    if (scene != 6)
        return true;
    int lift = 40 + 8 * t;
    return lift <= 45 || lift > 84;
}

void checkData(const Reference &ref, int scene, int t, int source, const U *words) {
    bool bit = source >= 6 && certified(scene, t);
    for (int y = 0; y < Z; y++)
        for (int x = 0; x < Z; x++) {
            int k = x + y * Z, z = ref.depth[k], h = floorDepth(x, y) - z;
            if (source <= 4) {
                if (source == 3 || source == 4)
                    test(int(words[k]) == z, "depth image");
                else
                    test(static_cast<const float *>(static_cast<const void *>(words))[k] * 65536 ==
                             z,
                         "depth pairs");
            } else if (!bit) {
                int byte = (words[k / 4] >> (8 * (k % 4))) & 255;
                test(byte == clamp(h - 45, 0, 40), "packed height");
            } else {
                test(h <= 45 || h > 84, "invalid binary certificate");
                int index = source == 6 ? k / 32 : (y / 4 * 64 + x / 32) * 4 + y % 4;
                test(((words[index] >> (x % 32)) & 1) == U(h <= 45), "packed visibility");
            }
        }
}

// Negative control. Collapse every tap to a single visibility decision at
// the depth of its own texel, ignoring changes in receiver position.
U wrongBinary(const Reference &ref, int scene, int t) {
    vector<U> lit(Z * Z);
    for (int i = 0; i < Z * Z; i++)
        lit[i] = ref.depth[i] >= floorDepth(i % Z, i / Z) - 64;
    int misses = 0;
#pragma omp parallel for num_threads(4) reduction(+ : misses)
    for (int q = 0; q < S * S; q++) {
        Projection p(q % S, q / S, scene, t);
        int x = p.u / 16 - 3, y = p.v / 16 - 3, fx = p.u % 16, fy = p.v % 16;
        U sum = 0;
        for (int j = 0; j < 8; j++) {
            U a = 0;
            for (int i = 0; i < 8; i++)
                a += lit[x + i + (y + j) * Z] * (i == 0 ? 16 - fx : i == 7 ? fx : 16);
            sum += a * (j == 0 ? 16 - fy : j == 7 ? fy : 16);
        }
        misses += sum != ref.visible[q];
    }
    return U(misses);
}
