export function createBuffers(device, grid) {
    const vertexCount = grid.vertexCount;
    
    const positionSize = vertexCount * 4 * 4;
    const velocitySize = vertexCount * 4 * 4;
    const neighborSize = grid.neighborData.byteLength;
    const indexSize = grid.indices.byteLength;
    const uniformSize = 64;
    
    const positionBufferA = device.createBuffer({
        size: positionSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        mappedAtCreation: true
    });
    new Float32Array(positionBufferA.getMappedRange()).set(grid.positions);
    positionBufferA.unmap();
    
    const positionBufferB = device.createBuffer({
        size: positionSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        mappedAtCreation: true
    });
    new Float32Array(positionBufferB.getMappedRange()).set(grid.positions);
    positionBufferB.unmap();
    
    const prevPositionBuffer = device.createBuffer({
        size: positionSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true
    });
    new Float32Array(prevPositionBuffer.getMappedRange()).set(grid.prevPositions);
    prevPositionBuffer.unmap();
    
    const velocityBuffer = device.createBuffer({
        size: velocitySize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true
    });
    new Float32Array(velocityBuffer.getMappedRange()).set(grid.velocities);
    velocityBuffer.unmap();
    
    const neighborBuffer = device.createBuffer({
        size: neighborSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true
    });
    new Float32Array(neighborBuffer.getMappedRange()).set(grid.neighborData);
    neighborBuffer.unmap();
    
    const indexBuffer = device.createBuffer({
        size: indexSize,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true
    });
    new Uint32Array(indexBuffer.getMappedRange()).set(grid.indices);
    indexBuffer.unmap();
    
    const uniformBuffer = device.createBuffer({
        size: uniformSize,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
    });
    
    const fixedBuffer = device.createBuffer({
        size: vertexCount * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true
    });
    new Uint32Array(fixedBuffer.getMappedRange()).set(grid.isFixed);
    fixedBuffer.unmap();
    
    const drivenBuffer = device.createBuffer({
        size: vertexCount * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true
    });
    new Uint32Array(drivenBuffer.getMappedRange()).set(grid.isDriven);
    drivenBuffer.unmap();

    grid.generateWireframeIndices();

    const wireframeIndexBuffer = device.createBuffer({
        size: grid.wireframeIndices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true
    });
    new Uint32Array(wireframeIndexBuffer.getMappedRange()).set(grid.wireframeIndices);
    wireframeIndexBuffer.unmap();
    
    const wireframeColors = new Float32Array(grid.vertexCount * 4);
    for (let i = 0; i < grid.vertexCount; i++) {
        wireframeColors[i * 4 + 0] = 0.15;
        wireframeColors[i * 4 + 1] = 0.15;
        wireframeColors[i * 4 + 2] = 0.15;
        wireframeColors[i * 4 + 3] = 1.0;
    }
    const wireframeColorBuffer = device.createBuffer({
        size: wireframeColors.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        mappedAtCreation: true
    });
    new Float32Array(wireframeColorBuffer.getMappedRange()).set(wireframeColors);
    wireframeColorBuffer.unmap();

    return {
        positionBufferA,
        positionBufferB,
        prevPositionBuffer,
        velocityBuffer,
        neighborBuffer,
        indexBuffer,
        uniformBuffer,
        fixedBuffer,
        drivenBuffer,
        wireframeIndexBuffer,
        wireframeColorBuffer,
        vertexCount,
        neighborStride: grid.neighborDataStride,
        indexCount: grid.indices.length,
        wireframeIndexCount: grid.wireframeIndexCount
    };
}