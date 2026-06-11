import { PBD_PARAMS } from '../physics/pbd.js';
import {
    updateCameraBuffer,
    updatePhysicsUniforms,
    createVertexColorBuffer,
    createCameraBuffer,
    initPingPongBuffer,
    createComputeBindGroupLayout,
    createRenderBindGroupLayout,
    createComputePipelines,
    createRenderPipeline,
    encodePredictPass,
    encodeSolvePass,
    copyBuffer
} from './pipeline_utils.js';

export class PipelineManager {
    constructor(device, buffers, grid) {
        this.device = device;
        this.buffers = buffers;
        this.grid = grid;
        this.gravityEnabled = true;
        this.time = 0;
        this.canvasFormat = null;
        
        this.cameraTarget = [0, 0, 0];
        this.cameraDistance = 3.2;
        const ax = 2.0 * Math.PI / 180;
        const ay = 0.6 * Math.PI / 180;
        this.camDir = [
            Math.sin(ay) * Math.cos(ax),
            Math.sin(ax),
            Math.cos(ay) * Math.cos(ax)
        ];
        this.cameraUp = [0, 1, 0];
        
        this.cameraAngleX = ax;
        this.cameraAngleY = ay;
    }

    async init() {
        this.canvasFormat = navigator.gpu.getPreferredCanvasFormat();
        await this._loadShaders();
        this._createLayoutsAndPipelines();
        this._createBuffersAndGroups();
    }

    async _loadShaders() {
        const [computeRes, renderRes] = await Promise.all([
            fetch('js/webgpu/shaders/cloth.wgsl'),
            fetch('js/webgpu/shaders/render.wgsl')
        ]);
        this.computeShaderCode = await computeRes.text();
        this.renderShaderCode = await renderRes.text();
    }

    _createLayoutsAndPipelines() {
        this.computeBindGroupLayout = createComputeBindGroupLayout(this.device);
        const computePipelineLayout = this.device.createPipelineLayout({
            bindGroupLayouts: [this.computeBindGroupLayout]
        });
        const computeShader = this.device.createShaderModule({ code: this.computeShaderCode });
        const computePipelines = createComputePipelines(this.device, computeShader, computePipelineLayout);
        this.predictPipeline = computePipelines.predict;
        this.solvePipeline = computePipelines.solve;
        this.velocityPipeline = computePipelines.velocity;
        this.drivenPipeline = computePipelines.driven;

        this.renderBindGroupLayout = createRenderBindGroupLayout(this.device);
        const renderPipelineLayout = this.device.createPipelineLayout({
            bindGroupLayouts: [this.renderBindGroupLayout]
        });
        const renderShader = this.device.createShaderModule({ code: this.renderShaderCode });
        this.renderPipeline = createRenderPipeline(this.device, renderShader, renderPipelineLayout, this.canvasFormat, 'triangle-list');
        this.wireframePipeline = createRenderPipeline(this.device, renderShader, renderPipelineLayout, this.canvasFormat, 'line-list');
    }

    _createBuffersAndGroups() {
        this.colorBuffer = createVertexColorBuffer(this.device, this.grid);
        this.cameraBuffer = createCameraBuffer(this.device);
        this._updateCamera();

        this.computeBindGroupA = this._createComputeBindGroup(
            this.buffers.positionBufferA,
            this.buffers.positionBufferB
        );
        this.computeBindGroupB = this._createComputeBindGroup(
            this.buffers.positionBufferB,
            this.buffers.positionBufferA
        );

        this.renderBindGroup = this.device.createBindGroup({
            layout: this.renderBindGroupLayout,
            entries: [{ binding: 0, resource: { buffer: this.cameraBuffer } }]
        });

        initPingPongBuffer(this.device, this.buffers.positionBufferA, this.buffers.positionBufferB, this.buffers.vertexCount);
    }

    _createComputeBindGroup(readBuffer, writeBuffer) {
        return this.device.createBindGroup({
            layout: this.computeBindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: this.buffers.uniformBuffer } },
                { binding: 1, resource: { buffer: readBuffer } },
                { binding: 2, resource: { buffer: writeBuffer } },
                { binding: 3, resource: { buffer: this.buffers.velocityBuffer } },
                { binding: 4, resource: { buffer: this.buffers.neighborBuffer } },
                { binding: 5, resource: { buffer: this.buffers.fixedBuffer } },
                { binding: 6, resource: { buffer: this.buffers.drivenBuffer } },
                { binding: 7, resource: { buffer: this.buffers.prevPositionBuffer } }
            ]
        });
    }

    _updateCamera() {
        const t = this.cameraTarget;
        const d = this.camDir;

        this.cameraEye = [
            t[0] + d[0] * this.cameraDistance,
            t[1] + d[1] * this.cameraDistance,
            t[2] + d[2] * this.cameraDistance
        ];
        this.cameraPosition = updateCameraBuffer(
            this.device, this.cameraBuffer, this.cameraEye, this.cameraTarget, this.cameraUp
        );
    }

    setGravity(enabled) {
        this.gravityEnabled = enabled;
        this.reset();
    }

    reset() {
        const device = this.device;
        device.queue.writeBuffer(this.buffers.positionBufferA, 0, this.grid.positions);
        device.queue.writeBuffer(this.buffers.positionBufferB, 0, this.grid.positions);
        device.queue.writeBuffer(this.buffers.prevPositionBuffer, 0, this.grid.prevPositions);
        device.queue.writeBuffer(this.buffers.velocityBuffer, 0, this.grid.velocities);
        this.time = 0;
    }

    updateCameraAngles(dx, dy) {
        const sensitivity = 0.005;
        const MAX_ELEV = 89 * Math.PI / 180;

        this.cameraAngleY -= dx * sensitivity;
        this.cameraAngleX = Math.max(-MAX_ELEV, Math.min(MAX_ELEV, this.cameraAngleX + dy * sensitivity));

        const el = this.cameraAngleX;
        const az = this.cameraAngleY;

        this.camDir = [
            Math.cos(el) * Math.sin(az),
            Math.sin(el),
            Math.cos(el) * Math.cos(az)
        ];
        
        this.cameraUp = [0, 1, 0];

        this._updateCamera();
    }

    updateZoom(delta) {
        let newDist = this.cameraDistance * Math.exp(-delta * 0.001);
        this.cameraDistance = Math.max(0.5, Math.min(20, newDist));
        this._updateCamera();
    }

    updateUniforms(dt) {
        this.time += dt;
        updatePhysicsUniforms(
            this.device,
            this.buffers.uniformBuffer,
            dt,
            this.time,
            this.gravityEnabled,
            this.buffers.vertexCount,
            this.buffers.neighborStride
        );
    }

    encodeComputePass(encoder) {
        encodePredictPass(encoder, this.predictPipeline, this.computeBindGroupA, this.buffers.vertexCount);

        let readIsB = true;
        for (let i = 0; i < PBD_PARAMS.solverIterations; i++) {
            const bg = readIsB ? this.computeBindGroupB : this.computeBindGroupA;
            encodeSolvePass(encoder, this.solvePipeline, bg, this.buffers.vertexCount);
            readIsB = !readIsB;
        }

        if (PBD_PARAMS.solverIterations % 2 === 0) {
            copyBuffer(encoder, this.buffers.positionBufferB, this.buffers.positionBufferA, this.buffers.vertexCount * 16);
        }

        encodePredictPass(encoder, this.velocityPipeline, this.computeBindGroupA, this.buffers.vertexCount);
        encodePredictPass(encoder, this.drivenPipeline, this.computeBindGroupA, this.buffers.vertexCount);
        copyBuffer(encoder, this.buffers.positionBufferB, this.buffers.positionBufferA, this.buffers.vertexCount * 16);
    }

    encodeRenderPass(encoder, textureView, depthTextureView) {
        const pass = encoder.beginRenderPass({
            colorAttachments: [{
                view: textureView,
                clearValue: { r: 0.05, g: 0.06, b: 0.1, a: 1.0 },
                loadOp: 'clear',
                storeOp: 'store'
            }],
            depthStencilAttachment: {
                view: depthTextureView,
                depthClearValue: 1.0,
                depthLoadOp: 'clear',
                depthStoreOp: 'store'
            }
        });

        pass.setPipeline(this.renderPipeline);
        pass.setBindGroup(0, this.renderBindGroup);
        pass.setVertexBuffer(0, this.buffers.positionBufferA);
        pass.setVertexBuffer(1, this.colorBuffer);
        pass.setIndexBuffer(this.buffers.indexBuffer, 'uint32');
        pass.drawIndexed(this.buffers.indexCount);

        pass.setPipeline(this.wireframePipeline);
        pass.setBindGroup(0, this.renderBindGroup);
        pass.setVertexBuffer(0, this.buffers.positionBufferA);
        pass.setVertexBuffer(1, this.buffers.wireframeColorBuffer);
        pass.setIndexBuffer(this.buffers.wireframeIndexBuffer, 'uint32');
        pass.drawIndexed(this.buffers.wireframeIndexCount);

        pass.end();
    }

    getDepthTexture(width, height) {
        if (!this.depthTexture || this.depthTexture.width !== width || this.depthTexture.height !== height) {
            if (this.depthTexture) this.depthTexture.destroy();
            this.depthTexture = this.device.createTexture({
                size: [width, height],
                format: 'depth24plus',
                usage: GPUTextureUsage.RENDER_ATTACHMENT
            });
        }
        return this.depthTexture;
    }
}
