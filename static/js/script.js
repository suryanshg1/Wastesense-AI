document.addEventListener('DOMContentLoaded', () => {
    const uploadZone = document.getElementById('upload-zone');
    const fileInput = document.getElementById('file-input');
    const previewContainer = document.getElementById('preview-container');
    const imagePreview = document.getElementById('image-preview');
    const scanLine = document.getElementById('scan-line');
    const loader = document.getElementById('loader');

    const resultPanel = document.getElementById('result-panel');
    const resultWasteType = document.getElementById('result-waste-type');
    const resultMaterial = document.getElementById('result-material');
    const resultAction = document.getElementById('result-action');
    const resultReason = document.getElementById('result-reason');
    const resultOcr = document.getElementById('result-ocr');
    const confidenceBadge = document.getElementById('confidence-badge');
    const heatmapSwitch = document.getElementById('heatmap-switch');

    let currentOriginalImage = null;
    let currentHeatmapImage = null;

    // Drag & Drop
    uploadZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadZone.classList.add('dragover');
    });

    uploadZone.addEventListener('dragleave', () => {
        uploadZone.classList.remove('dragover');
    });

    uploadZone.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    // File Input
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) {
            handleFile(e.target.files[0]);
        }
    });

    function handleFile(file) {
        if (!file.type.startsWith('image/')) {
            alert('Please upload an image file');
            return;
        }

        // Show Preview
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            previewContainer.classList.remove('hidden');
            scanLine.classList.remove('hidden');

            // Start Upload
            uploadImage(file);
        };
        reader.readAsDataURL(file);
    }

    async function uploadImage(file) {
        const formData = new FormData();
        formData.append('file', file);

        loader.classList.remove('hidden');

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) throw new Error('Prediction failed');

            const data = await response.json();
            displayResults(data);
        } catch (error) {
            console.error(error);
            alert('Error analyzing image');
        } finally {
            loader.classList.add('hidden');
            scanLine.classList.add('hidden'); // Stop scan
        }
    }

    function displayResults(data) {
        currentOriginalImage = data.image_url;
        currentHeatmapImage = data.heatmap_url;

        // Reset Heatmap switch
        heatmapSwitch.checked = false;
        imagePreview.src = currentOriginalImage;

        // Content
        resultWasteType.innerText = data.result.waste_type;
        resultMaterial.innerText = data.result.material_type;
        resultAction.innerText = data.result.action;

        // Reset Heatmap logic
        heatmapSwitch.onclick = () => {
            if (heatmapSwitch.checked) {
                imagePreview.src = currentHeatmapImage;
            } else {
                imagePreview.src = currentOriginalImage;
            }
        };

        // Typewriter for Reason
        if (window.typeWriter) {
            window.typeWriter(resultReason, data.result.reason, 20);
        } else {
            resultReason.innerText = data.result.reason;
        }

        resultOcr.innerText = data.result.ocr_text;
        resultOcr.innerText = data.result.ocr_text;

        // Confidence Meter Animation
        const percentage = Math.round(parseFloat(data.result.confidence) * 100);
        const bar = document.getElementById('confidence-bar');
        const text = document.getElementById('confidence-text');

        // Reset width first to trigger animation if re-running
        bar.style.width = '0%';
        text.innerText = `${percentage}% Match`;

        setTimeout(() => {
            bar.style.width = `${percentage}%`;
        }, 100);

        // Gemini Logic
        const geminiBox = document.getElementById('gemini-box');
        const geminiMsg = document.getElementById('gemini-message');

        if (data.gemini_data) {
            geminiBox.classList.remove('hidden');
            geminiMsg.innerText = data.gemini_data.message;

            // Visual Style
            if (data.gemini_data.type === 'verification') {
                geminiBox.style.borderLeft = '4px solid #00f260'; // Green
                geminiBox.querySelector('h5').innerHTML = '<i class="fas fa-check-circle"></i> Verification';
            } else if (data.gemini_data.type === 'correction') {
                geminiBox.style.borderLeft = '4px solid #ff416c'; // Red
                geminiBox.querySelector('h5').innerHTML = '<i class="fas fa-exclamation-triangle"></i> AI Correction';
            } else {
                geminiBox.style.borderLeft = '4px solid #f2994a'; // Orange/Assistant
                geminiBox.querySelector('h5').innerHTML = '<i class="fas fa-robot"></i> AI Assistant';
            }
        } else {
            geminiBox.classList.add('hidden');
        }

        // Action color coding
        const actionBox = document.getElementById('action-box');
        const cat = data.result.disposal_category.toLowerCase();

        if (cat.includes('dry') || cat.includes('recycle') || cat.includes('paper') || cat.includes('glass')) {
            actionBox.style.background = 'linear-gradient(45deg, rgba(5, 117, 230, 0.2), rgba(0, 242, 96, 0.2))';
            celebrateSuccess();
        } else if (cat.includes('hazard') || cat.includes('special')) {
            actionBox.style.background = 'linear-gradient(45deg, rgba(255, 65, 108, 0.2), rgba(255, 75, 43, 0.2))';
        } else {
            actionBox.style.background = 'rgba(255, 255, 255, 0.1)';
        }

        // Show Panel
        resultPanel.classList.remove('hidden');
        resultPanel.scrollIntoView({ behavior: 'smooth' });
    }

    // 3. Simple Confetti
    function celebrateSuccess() {
        const colors = ['#00f260', '#0575E6', '#f2994a', '#e73c7e', '#fff'];

        for (let i = 0; i < 50; i++) {
            const confetti = document.createElement('div');
            confetti.classList.add('confetti');

            // Random properties
            const bg = colors[Math.floor(Math.random() * colors.length)];
            const left = Math.random() * 100 + 'vw';
            const animDuration = Math.random() * 3 + 2 + 's'; // 2-5s
            const animDelay = Math.random() * 0.5 + 's';

            confetti.style.background = bg;
            confetti.style.left = left;
            confetti.style.top = '-10px';
            confetti.style.animationDuration = animDuration;
            confetti.style.animationDelay = animDelay;

            document.body.appendChild(confetti);

            // Cleanup
            setTimeout(() => {
                confetti.remove();
            }, 5000);
        }
    }

    // 4. Zero Gravity Floating Icons
    function createParticles() {
        // Only run if not already created
        if (document.querySelector('.particle-container')) return;

        const container = document.createElement('div');
        container.classList.add('particle-container');
        document.body.prepend(container);

        const icons = [
            'fa-leaf', 'fa-recycle', 'fa-bottle-water',
            'fa-box-open', 'fa-glass-cheers', 'fa-battery-full',
            'fa-cloud', 'fa-trash-alt'
        ];

        const particleCount = 20;

        for (let i = 0; i < particleCount; i++) {
            const icon = document.createElement('i');
            const randomIcon = icons[Math.floor(Math.random() * icons.length)];

            icon.classList.add('fas', randomIcon, 'floating-icon');

            // Randomize visual properties
            const left = Math.random() * 100; // 0-100vw
            const size = Math.random() * 2 + 1; // 1rem to 3rem
            const duration = Math.random() * 20 + 10; // 10s to 30s (Slow float)
            const delay = Math.random() * 20; // 0-20s start delay
            const blur = Math.random() * 2; // Depth effect

            icon.style.left = `${left}vw`;
            icon.style.fontSize = `${size}rem`;
            icon.style.animationDuration = `${duration}s`;
            icon.style.animationDelay = `-${delay}s`; // Negative delay to start mid-animation
            icon.style.filter = `blur(${blur}px)`;

            container.appendChild(icon);
        }
    }

    /* ===========================
       VISUAL EFFECTS INITIALIZATION
       =========================== */
    // createParticles(); // Disabled per user request

    // 1. Holographic Tilt Effect (Disabled per user request)
    /*
    const cards = document.querySelectorAll('.card');
    cards.forEach(card => {
        card.addEventListener('mousemove', (e) => {
            const rect = card.getBoundingClientRect();
            const x = e.clientX - rect.left;
            const y = e.clientY - rect.top;
            const midX = rect.width / 2;
            const midY = rect.height / 2;
            const maxTilt = 15;
            const rotateY = ((x - midX) / midX) * maxTilt;
            const rotateX = -((y - midY) / midY) * maxTilt;
            card.style.transform = `perspective(1000px) rotateX(${rotateX}deg) rotateY(${rotateY}deg) scale(1.02)`;
        });
        card.addEventListener('mouseleave', () => {
            card.style.transform = 'perspective(1000px) rotateX(0) rotateY(0) scale(1)';
        });
    });
    */

    // 2. Typewriter Effect Helper
    window.typeWriter = function (element, text, speed = 30) {
        element.innerHTML = '';
        let i = 0;
        function type() {
            if (i < text.length) {
                element.innerHTML += text.charAt(i);
                i++;
                setTimeout(type, speed);
            }
        }
        type();
    };

}); // End DOMContentLoaded
