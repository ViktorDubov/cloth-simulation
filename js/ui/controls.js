export class UIControls {
    constructor(onGravityToggle) {
        this.gravityCheckbox = document.getElementById('gravity-toggle');
        this.fpsCounter = document.getElementById('fps-counter');
        this.cameraInfo = document.getElementById('camera-info');
        this.onGravityToggle = onGravityToggle;
        
        this._setupListeners();
    }


    _setupListeners() {
        this.gravityCheckbox.addEventListener('change', (e) => {
            this.onGravityToggle(e.target.checked);
        });
    }

    updateFPS(fps) {
        this.fpsCounter.textContent = `FPS: ${fps.toFixed(1)}`;
    }

    updateCameraInfo(angleX, angleY, position) {
        if (!this.cameraInfo) return;
        const toDeg = (rad) => (rad * 180 / Math.PI).toFixed(1);
        const f = (n) => n.toFixed(2);
        const pos = position || [0, 0, 0];
        this.cameraInfo.innerHTML =
            `Углы: X ${toDeg(angleX)}°, Y ${toDeg(angleY)}°<br>` +
            `Позиция: (${f(pos[0])}, ${f(pos[1])}, ${f(pos[2])})`;
    }



    showError(message) {
        const existing = document.querySelector('.error-message');
        if (existing) existing.remove();
        
        const div = document.createElement('div');
        div.className = 'error-message';
        div.textContent = message;
        document.body.appendChild(div);
    }

    showLoading(message) {
        const existing = document.querySelector('.loading');
        if (existing) existing.remove();
        
        const div = document.createElement('div');
        div.className = 'loading';
        div.textContent = message;
        document.body.appendChild(div);
        
        return div;
    }

    removeLoading() {
        const el = document.querySelector('.loading');
        if (el) el.remove();
    }
}