// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const previewImage = document.getElementById('previewImage');
const confThreshold = document.getElementById('confThreshold');
const confValue = document.getElementById('confValue');
const analyzeBtn = document.getElementById('analyzeBtn');
const resultsSection = document.getElementById('resultsSection');
const rsImage = document.getElementById('rsImage');
const yldImage = document.getElementById('yldImage');
const analysisReport = document.getElementById('analysisReport');

let selectedFile = null;

// Upload Area Click
uploadArea.addEventListener('click', () => {
    fileInput.click();
});

// File Input Change
fileInput.addEventListener('change', (e) => {
    handleFile(e.target.files[0]);
});

// Drag and Drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    handleFile(e.dataTransfer.files[0]);
});

// Confidence Threshold Slider
confThreshold.addEventListener('input', (e) => {
    confValue.textContent = e.target.value;
});

// Analyze Button
analyzeBtn.addEventListener('click', analyzeImage);

// Handle File
function handleFile(file) {
    if (!file) return;

    // Validate file type
    const validTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/bmp', 'image/tiff'];
    if (!validTypes.includes(file.type)) {
        alert('Please upload a valid image file (PNG, JPG, JPEG, BMP, TIFF)');
        return;
    }

    // Validate file size (16MB)
    if (file.size > 16 * 1024 * 1024) {
        alert('File size must be less than 16MB');
        return;
    }

    selectedFile = file;

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImage.src = e.target.result;
        previewImage.style.display = 'block';
        uploadArea.querySelector('.upload-placeholder').style.display = 'none';
    };
    reader.readAsDataURL(file);

    // Enable analyze button
    analyzeBtn.disabled = false;

    // Hide previous results
    resultsSection.style.display = 'none';
}

// Analyze Image
async function analyzeImage() {
    if (!selectedFile) return;

    // Show loading state
    analyzeBtn.disabled = true;
    analyzeBtn.querySelector('.btn-text').style.display = 'none';
    analyzeBtn.querySelector('.btn-loader').style.display = 'flex';

    // Prepare form data
    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('conf_threshold', confThreshold.value);

    try {
        const response = await fetch('/api/analyze', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            displayResults(data);
        } else {
            alert('Error: ' + data.error);
        }
    } catch (error) {
        alert('Error analyzing image: ' + error.message);
    } finally {
        // Reset button state
        analyzeBtn.disabled = false;
        analyzeBtn.querySelector('.btn-text').style.display = 'block';
        analyzeBtn.querySelector('.btn-loader').style.display = 'none';
    }
}

// Display Results
function displayResults(data) {
    // Show results section
    resultsSection.style.display = 'block';

    // Display annotated images
    if(data.rs_result && data.rs_result.image) {
        rsImage.src = data.rs_result.image;
    }
    if(data.yld_result && data.yld_result.image) {
        yldImage.src = data.yld_result.image;
    }

    // Display analysis report
    const analysis = data.analysis;
    let reportHTML = '';

    // Status badge
    const statusClass = analysis.status === 'healthy' ? 'status-healthy' : 'status-warning';
    const statusText = analysis.status === 'healthy' ? '✓ Healthy' : '⚠ Action Required';

    reportHTML += `
        <div class="status-badge ${statusClass}">
            ${statusText}
        </div>
        <p style="margin-bottom: 1.5rem; font-size: 1.125rem;">
            <strong>${analysis.message}</strong>
        </p>
    `;

    // Detection Counts
    reportHTML += '<h4 style="margin-bottom: 1rem; color: var(--gray-900);">Detection Details</h4>';

    // RS Stats
    const rsColor = analysis.rs_count > 0 ? 'var(--warning)' : 'var(--success)';
    reportHTML += `
        <div class="detection-item" style="border-left-color: ${rsColor}">
            <div class="detection-header">
                <span class="detection-class">Ring Spot (RS)</span>
            </div>
            <p class="detection-description">
                <strong>Count:</strong> ${analysis.rs_count}
            </p>
        </div>
    `;

    // YLD Stats
    const yldColor = analysis.yld_count > 0 ? 'var(--warning)' : 'var(--success)';
    reportHTML += `
        <div class="detection-item" style="border-left-color: ${yldColor}">
            <div class="detection-header">
                <span class="detection-class">Yellow Leaf Disease (YLD)</span>
            </div>
            <p class="detection-description">
                <strong>Count:</strong> ${analysis.yld_count}
            </p>
        </div>
    `;

    analysisReport.innerHTML = reportHTML;

    // Scroll to results
    resultsSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}