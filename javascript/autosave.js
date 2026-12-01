// Auto-save feature for Fooocus
// Persists the user's settings (prompt, styles, models, parameters) to localStorage
// and restores them on the next page load.

(function () {
    const STORAGE_KEY = 'fooocus_auto_save';
    const AUTOSAVE_INTERVAL_MS = 15000;

    // Inputs that are not worth persisting / are transient
    const SKIP_IDS = new Set([
        'positive_prompt',      // handled explicitly, restored from meta otherwise
        'image_seed',
        'generate_button',
        'reset_button',
        'load_parameter_button',
        'skip_button',
        'stop_button',
        'gradio_receiver_style_selections',
        'progress-bar',
        'final_gallery',
    ]);

    function isPersistable(el) {
        if (!el || !el.id) return false;
        if (SKIP_IDS.has(el.id)) return false;
        if (el.disabled || el.readOnly) return false;
        if (el.tagName === 'BUTTON') return false;
        return true;
    }

    function getValue(el) {
        if (el.type === 'checkbox' || el.type === 'radio') {
            return el.checked;
        }
        return el.value;
    }

    function setValue(el, value) {
        if (el.type === 'checkbox' || el.type === 'radio') {
            if (el.checked !== value) {
                el.click();
            }
            return;
        }
        if (el.value !== value) {
            el.value = value;
            el.dispatchEvent(new Event('input', { bubbles: true }));
            el.dispatchEvent(new Event('change', { bubbles: true }));
        }
    }

    function collectFields() {
        const fields = {};
        document.querySelectorAll('input[id], textarea[id], select[id]').forEach((el) => {
            if (!isPersistable(el)) return;
            fields[el.id] = getValue(el);
        });
        return fields;
    }

    function save() {
        try {
            const payload = {
                savedAt: Date.now(),
                fields: collectFields(),
            };
            localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
        } catch (e) {
            console.warn('[auto-save] could not save', e);
        }
    }

    function restore() {
        let payload;
        try {
            const raw = localStorage.getItem(STORAGE_KEY);
            if (!raw) return;
            payload = JSON.parse(raw);
        } catch (e) {
            console.warn('[auto-save] could not read saved state', e);
            return;
        }
        if (!payload || !payload.fields) return;

        Object.keys(payload.fields).forEach((id) => {
            const el = document.getElementById(id);
            if (!isPersistable(el)) return;
            setValue(el, payload.fields[id]);
        });

        const when = new Date(payload.savedAt).toLocaleString();
        console.log(`[auto-save] restored settings saved at ${when}`);
    }

    function clearSaved() {
        localStorage.removeItem(STORAGE_KEY);
        console.log('[auto-save] saved settings cleared');
    }

    function init() {
        restore();

        document.addEventListener('change', (event) => {
            if (isPersistable(event.target)) save();
        });

        document.addEventListener('input', (event) => {
            const el = event.target;
            if (!isPersistable(el)) return;
            // avoid thrashing localStorage on every keystroke in text areas
            if (el.tagName === 'TEXTAREA' || el.type === 'text') return;
            save();
        });

        // Save periodically to capture text fields too
        setInterval(save, AUTOSAVE_INTERVAL_MS);

        // Save when the page is being closed
        window.addEventListener('beforeunload', save);

        // Expose helpers so users can manage the saved state from the console
        window.fooocusAutoSave = { save, restore, clear: clearSaved };

        console.log('[auto-save] enabled');
    }

    // Wait for Gradio to finish rendering the UI
    if (document.readyState === 'complete') {
        setTimeout(init, 1000);
    } else {
        window.addEventListener('load', () => setTimeout(init, 1000));
    }
})();
