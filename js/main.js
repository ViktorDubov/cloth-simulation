import { initWebGPU } from './webgpu/device.js';
import { createBuffers } from './webgpu/buffers.js';
import { PipelineManager } from './webgpu/pipeline.js';
import { ClothGrid } from './physics/grid.js';
import { UIControls } from './ui/controls.js';
import { PBD_PARAMS } from './physics/pbd.js';

async function main() {
    const canvas = document.getElementById('canvas');
    let pipelineManager = null;

    const ui = new UIControls((enabled) => {
        if (pipelineManager) {
            pipelineManager.setGravity(enabled);
        }
    });

    ui.showLoading('Инициализация WebGPU...');

    try {
        const { device, context, format } = await initWebGPU(canvas);
        ui.removeLoading();

        function resizeCanvas() {
            const dpr = Math.min(window.devicePixelRatio, 2);
            canvas.width = window.innerWidth * dpr;
            canvas.height = window.innerHeight * dpr;
            canvas.style.width = window.innerWidth + 'px';
            canvas.style.height = window.innerHeight + 'px';
            if (pipelineManager) {
                pipelineManager._updateCamera();
            }
        }
        resizeCanvas();
        window.addEventListener('resize', resizeCanvas);

        const GRID_SIZE = 32;
        const SPACING = 0.06;
        const grid = new ClothGrid(GRID_SIZE, SPACING);

        const buffers = createBuffers(device, grid);

        pipelineManager = new PipelineManager(device, buffers, grid);
        await pipelineManager.init();

        let isDragging = false;
        let lastMouseX = 0;
        let lastMouseY = 0;

        canvas.addEventListener('mousedown', (e) => {
            isDragging = true;
            lastMouseX = e.clientX;
            lastMouseY = e.clientY;
        });

        canvas.addEventListener('mousemove', (e) => {
            if (!isDragging) return;
            const dx = e.clientX - lastMouseX;
            const dy = e.clientY - lastMouseY;
            pipelineManager.updateCameraAngles(dx, dy);
            lastMouseX = e.clientX;
            lastMouseY = e.clientY;
        });

        canvas.addEventListener('mouseup', () => { isDragging = false; });
        canvas.addEventListener('mouseleave', () => { isDragging = false; });

        canvas.addEventListener('wheel', (e) => {
            e.preventDefault();
            pipelineManager.updateZoom(e.deltaY);
        }, { passive: false });

        let lastTime = performance.now();
        let frameCount = 0;
        let fpsTime = 0;

        function frameLoop() {
            const now = performance.now();
            const rawDt = (now - lastTime) / 1000;
            lastTime = now;

            const dt = Math.min(rawDt, PBD_PARAMS.dt * 2);

            frameCount++;
            fpsTime += rawDt;
            if (fpsTime >= 0.5) {
                ui.updateFPS(frameCount / fpsTime);
                frameCount = 0;
                fpsTime = 0;
            }

            pipelineManager.updateUniforms(dt);

            ui.updateCameraInfo(
                pipelineManager.cameraAngleX,
                pipelineManager.cameraAngleY,
                pipelineManager.cameraPosition
            );

            const texture = context.getCurrentTexture();
            const textureView = texture.createView();
            const depthTexture = pipelineManager.getDepthTexture(canvas.width, canvas.height);
            const depthTextureView = depthTexture.createView();

            const commandEncoder = device.createCommandEncoder();

            pipelineManager.encodeComputePass(commandEncoder);

            pipelineManager.encodeRenderPass(commandEncoder, textureView, depthTextureView);

            device.queue.submit([commandEncoder.finish()]);

            requestAnimationFrame(frameLoop);
        }

        requestAnimationFrame(frameLoop);

    } catch (error) {
        ui.removeLoading();
        ui.showError('Ошибка: ' + error.message);
        console.error(error);
    }
}

main();
