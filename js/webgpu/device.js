export async function initWebGPU(canvas) {
    if (!navigator.gpu) {
        throw new Error('WebGPU не поддерживается в этом браузере. Используйте Chrome 113+ или Edge 113+.');
    }

    const adapter = await navigator.gpu.requestAdapter({
        powerPreference: 'high-performance'
    });

    if (!adapter) {
        throw new Error('Не удалось получить WebGPU адаптер.');
    }

    const device = await adapter.requestDevice({
        requiredFeatures: [],
        requiredLimits: {}
    });

    const context = canvas.getContext('webgpu');
    if (!context) {
        throw new Error('Не удалось получить WebGPU контекст canvas.');
    }

    const format = navigator.gpu.getPreferredCanvasFormat();
    
    context.configure({
        device: device,
        format: format,
        alphaMode: 'premultiplied',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC
    });

    return { device, context, format };
}