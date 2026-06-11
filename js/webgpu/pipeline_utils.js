import { PBD_PARAMS } from '../physics/pbd.js';

export function mat4Multiply(a, b) {
    const out = new Float32Array(16);
    for (let i = 0; i < 4; i++) {      
        for (let j = 0; j < 4; j++) {
            let sum = 0;
            for (let k = 0; k < 4; k++) {
                sum += a[k * 4 + i] * b[j * 4 + k];
            }
            out[j * 4 + i] = sum;
        }
    }
    return out;
}

export function perspectiveMatrix(fov, aspect, near, far) {
    const f = 1.0 / Math.tan(fov / 2);
    const nf = 1.0 / (near - far);
    return new Float32Array([
        f / aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, far * nf, -1,
        0, 0, near * far * nf, 0
    ]);
}

export function lookAt(eye, center, up) {
    let z0 = eye[0] - center[0], z1 = eye[1] - center[1], z2 = eye[2] - center[2];
    let len = Math.sqrt(z0 * z0 + z1 * z1 + z2 * z2);
    z0 /= len; z1 /= len; z2 /= len;
    let x0 = up[1] * z2 - up[2] * z1, x1 = up[2] * z0 - up[0] * z2, x2 = up[0] * z1 - up[1] * z0;
    len = Math.sqrt(x0 * x0 + x1 * x1 + x2 * x2);
    x0 /= len; x1 /= len; x2 /= len;
    let y0 = z1 * x2 - z2 * x1, y1 = z2 * x0 - z0 * x2, y2 = z0 * x1 - z1 * x0;

    return new Float32Array([
        x0, y0, z0, 0,
        x1, y1, z1, 0,
        x2, y2, z2, 0,
        -(x0 * eye[0] + x1 * eye[1] + x2 * eye[2]),
        -(y0 * eye[0] + y1 * eye[1] + y2 * eye[2]),
        -(z0 * eye[0] + z1 * eye[1] + z2 * eye[2]),
        1
    ]);
}

export function updateCameraBuffer(device, cameraBuffer, eye, cameraTarget, up = [0, 1, 0]) {
    const view = lookAt(eye, cameraTarget, up);
    const proj = perspectiveMatrix(Math.PI / 4, window.innerWidth / window.innerHeight, 0.1, 100);
    
    const viewProj = mat4Multiply(proj, view);

    const cameraData = new Float32Array(20);
    cameraData.set(viewProj, 0);
    cameraData.set(eye, 16);

    device.queue.writeBuffer(cameraBuffer, 0, cameraData);

    return eye;
}

export function updatePhysicsUniforms(device, uniformBuffer, dt, time, gravityEnabled, vertexCount, neighborStride) {
    const uniformData = new Float32Array(16);
    uniformData[0] = dt;
    uniformData[1] = 1.0 / dt;
    uniformData[2] = gravityEnabled ? 1.0 : 0.0;
    uniformData[3] = PBD_PARAMS.solverIterations;
    uniformData[4] = vertexCount;
    uniformData[5] = 0;
    uniformData[6] = time;
    uniformData[7] = neighborStride;

    device.queue.writeBuffer(uniformBuffer, 0, uniformData);
}

export function createVertexColorBuffer(device, grid) {
    const colors = new Float32Array(grid.vertexCount * 4);
    for (let i = 0; i < grid.vertexCount; i++) {
        const idx = i * 4;
        if (grid.isFixed[i] === 1) {
            colors[idx + 0] = 1.0;
            colors[idx + 1] = 0.2;
            colors[idx + 2] = 0.2;
        } else if (grid.isDriven[i] === 1) {
            colors[idx + 0] = 0.2;
            colors[idx + 1] = 0.4;
            colors[idx + 2] = 1.0;
        } else {
            colors[idx + 0] = 0.85;
            colors[idx + 1] = 0.9;
            colors[idx + 2] = 1.0;
        }
        colors[idx + 3] = 1.0;
    }
    const buffer = device.createBuffer({
        size: colors.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true
    });
    new Float32Array(buffer.getMappedRange()).set(colors);
    buffer.unmap();
    return buffer;
}

export function createCameraBuffer(device) {
    return device.createBuffer({
        size: 80,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });
}

export function initPingPongBuffer(device, bufferA, bufferB, vertexCount) {
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(bufferA, 0, bufferB, 0, vertexCount * 16);
    device.queue.submit([encoder.finish()]);
}

export function createComputeBindGroupLayout(device) {
    return device.createBindGroupLayout({
        entries: [
            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
            { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
            { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
        ]
    });
}

export function createRenderBindGroupLayout(device) {
    return device.createBindGroupLayout({
        entries: [
            {
                binding: 0,
                visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
                buffer: { type: 'uniform' }
            }
        ]
    });
}

export function createComputePipelines(device, computeShaderModule, layout) {
    return {
        predict: device.createComputePipeline({
            layout,
            compute: { module: computeShaderModule, entryPoint: 'predictPositions' }
        }),
        solve: device.createComputePipeline({
            layout,
            compute: { module: computeShaderModule, entryPoint: 'solveConstraints' }
        }),
        velocity: device.createComputePipeline({
            layout,
            compute: { module: computeShaderModule, entryPoint: 'updateVelocities' }
        }),
        driven: device.createComputePipeline({
            layout,
            compute: { module: computeShaderModule, entryPoint: 'applyDriven' }
        })
    };
}

export function createRenderPipeline(device, renderShaderModule, layout, canvasFormat, topology) {
    return device.createRenderPipeline({
        layout,
        vertex: {
            module: renderShaderModule,
            entryPoint: 'vsMain',
            buffers: [
                {
                    arrayStride: 16,
                    attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }]
                },
                {
                    arrayStride: 16,
                    attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }]
                }
            ]
        },
        fragment: {
            module: renderShaderModule,
            entryPoint: 'fsMain',
            targets: [{
                format: canvasFormat,
                blend: {
                    color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
                    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }
                }
            }]
        },
        primitive: {
            topology,
            cullMode: 'none'
        },
        depthStencil: {
            depthWriteEnabled: true,
            depthCompare: 'less',
            format: 'depth24plus'
        }
    });
}

export function encodePredictPass(encoder, pipeline, bindGroup, vertexCount) {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(vertexCount / 256));
    pass.end();
}

export function encodeSolvePass(encoder, pipeline, bindGroup, vertexCount) {
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(vertexCount / 256));
    pass.end();
}

export function copyBuffer(encoder, src, dst, size) {
    encoder.copyBufferToBuffer(src, 0, dst, 0, size);
}
