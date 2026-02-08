/**
 * AI Threat Detection System - Frontend JavaScript
 * Handles file upload, API communication, and UI updates
 */

// ===== Configuration =====
const API_BASE = '/api';

// ===== DOM Elements =====
const uploadArea = document.getElementById('upload-area');
const fileInput = document.getElementById('file-input');
const scanProgress = document.getElementById('scan-progress');
const progressFill = document.getElementById('progress-fill');
const progressText = document.getElementById('progress-text');
const resultCard = document.getElementById('result-card');
const scanAgainBtn = document.getElementById('scan-again-btn');

// ===== Event Listeners =====

document.addEventListener('DOMContentLoaded', () => {
    initUploadArea();
    loadDashboardData();
    setupNavigation();
});

function initUploadArea() {
    // Click to upload
    uploadArea.addEventListener('click', () => fileInput.click());

    // File selected
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });

    // Drag and drop
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('drag-over');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('drag-over');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('drag-over');

        const files = e.dataTransfer.files;
        if (files.length > 0) {
            handleFileUpload(files[0]);
        }
    });

    // Scan again button
    scanAgainBtn.addEventListener('click', resetUploadUI);

    // Refresh predictions button
    document.getElementById('refresh-predictions')?.addEventListener('click', loadPredictions);
}

function setupNavigation() {
    document.querySelectorAll('.nav-link').forEach(link => {
        link.addEventListener('click', (e) => {
            if (link.getAttribute('href')?.startsWith('#')) {
                e.preventDefault();
                const targetId = link.getAttribute('href').slice(1);
                const targetSection = document.getElementById(targetId);

                if (targetSection) {
                    targetSection.scrollIntoView({ behavior: 'smooth' });

                    // Update active state
                    document.querySelectorAll('.nav-link').forEach(l => l.classList.remove('active'));
                    link.classList.add('active');
                }
            }
        });
    });
}

// ===== File Upload =====

async function handleFileUpload(file) {
    // Validate file type
    if (!file.name.toLowerCase().endsWith('.exe')) {
        showError('Invalid file type. Please upload an .exe file.');
        return;
    }

    // Validate file size (50MB max)
    const maxSize = 50 * 1024 * 1024;
    if (file.size > maxSize) {
        showError('File too large. Maximum size is 50MB.');
        return;
    }

    // Show progress
    showProgress();

    try {
        // Create form data
        const formData = new FormData();
        formData.append('file', file);

        // Simulate progress
        let progress = 0;
        const progressInterval = setInterval(() => {
            progress += Math.random() * 15;
            if (progress > 90) progress = 90;
            updateProgress(progress, 'Analyzing file structure...');
        }, 200);

        // Make API request
        const response = await fetch(`${API_BASE}/upload`, {
            method: 'POST',
            body: formData
        });

        clearInterval(progressInterval);

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || 'Upload failed');
        }

        const result = await response.json();

        // Complete progress
        updateProgress(100, 'Analysis complete!');

        // Show result after brief delay
        setTimeout(() => {
            showResult(result);
            loadDashboardData(); // Refresh dashboard
        }, 500);

    } catch (error) {
        console.error('Upload error:', error);
        showError(error.message || 'Failed to analyze file');
        resetUploadUI();
    }
}

// ===== Progress UI =====

function showProgress() {
    uploadArea.classList.add('hidden');
    resultCard.classList.add('hidden');
    scanProgress.classList.remove('hidden');
    updateProgress(0, 'Starting analysis...');
}

function updateProgress(percent, text) {
    progressFill.style.width = `${percent}%`;
    progressText.textContent = text;
}

// ===== Result Display =====

function showResult(result) {
    scanProgress.classList.add('hidden');
    resultCard.classList.remove('hidden');

    // Set malware/benign styling
    if (result.is_malware) {
        resultCard.classList.add('malware');
        document.getElementById('result-icon').textContent = '⚠️';
    } else {
        resultCard.classList.remove('malware');
        document.getElementById('result-icon').textContent = '✓';
    }

    // Update content
    document.getElementById('result-status').textContent =
        result.is_malware ? 'Threat Detected!' : 'File is Safe';
    document.getElementById('result-filename').textContent = result.filename;
    document.getElementById('prediction-value').textContent = result.prediction;

    // Update confidence bar
    const confidencePercent = Math.round(result.confidence * 100);
    document.getElementById('confidence-fill').style.width = `${confidencePercent}%`;
    document.getElementById('confidence-value').textContent = `${confidencePercent}%`;

    // Update details
    document.getElementById('result-hash').textContent =
        result.file_hash.substring(0, 32) + '...';
    document.getElementById('result-model').textContent =
        formatModelName(result.model_used);
    document.getElementById('result-timestamp').textContent =
        formatTimestamp(result.timestamp);
}

function resetUploadUI() {
    resultCard.classList.add('hidden');
    scanProgress.classList.add('hidden');
    uploadArea.classList.remove('hidden');
    fileInput.value = '';
}

// ===== Dashboard Data =====

async function loadDashboardData() {
    await Promise.all([
        loadStatistics(),
        loadPredictions(),
        loadAlerts(),
        loadMetrics()
    ]);
}

async function loadStatistics() {
    try {
        const response = await fetch(`${API_BASE}/stats`);
        if (!response.ok) return;

        const stats = await response.json();

        document.getElementById('stat-total').textContent = stats.total_scans;
        document.getElementById('stat-malware').textContent = stats.total_malware;
        document.getElementById('stat-benign').textContent = stats.total_benign;
        document.getElementById('stat-alerts').textContent = stats.pending_alerts;
        document.getElementById('alert-badge').textContent = stats.pending_alerts;

    } catch (error) {
        console.error('Failed to load statistics:', error);
    }
}

async function loadPredictions() {
    try {
        const response = await fetch(`${API_BASE}/predictions?limit=10`);
        if (!response.ok) return;

        const data = await response.json();
        const tbody = document.getElementById('predictions-tbody');

        if (data.predictions.length === 0) {
            tbody.innerHTML = `
                <tr>
                    <td colspan="5" class="empty-state">
                        No scans yet. Upload a file to get started.
                    </td>
                </tr>
            `;
            return;
        }

        tbody.innerHTML = data.predictions.map(p => `
            <tr>
                <td>${escapeHtml(p.filename)}</td>
                <td>
                    <span class="status-badge ${p.prediction.toLowerCase()}">
                        ${p.prediction}
                    </span>
                </td>
                <td>${Math.round(p.confidence * 100)}%</td>
                <td style="font-family: monospace; font-size: 0.875rem;">
                    ${p.file_hash.substring(0, 16)}...
                </td>
                <td>${formatTimestamp(p.created_at)}</td>
            </tr>
        `).join('');

    } catch (error) {
        console.error('Failed to load predictions:', error);
    }
}

async function loadAlerts() {
    try {
        const response = await fetch(`${API_BASE}/alerts?acknowledged=false`);
        if (!response.ok) return;

        const data = await response.json();
        const alertsList = document.getElementById('alerts-list');

        if (data.alerts.length === 0) {
            alertsList.innerHTML = `
                <div class="empty-state">
                    <span class="empty-icon">🔒</span>
                    <p>No active alerts. System is secure.</p>
                </div>
            `;
            return;
        }

        alertsList.innerHTML = data.alerts.map(a => `
            <div class="alert-item" data-id="${a.id}">
                <div class="alert-content">
                    <h4>🚨 ${a.threat_level} Threat - ${escapeHtml(a.filename)}</h4>
                    <p>
                        Confidence: ${Math.round(a.confidence * 100)}% • 
                        Hash: <span class="mono">${a.file_hash.substring(0, 16)}...</span> • 
                        ${formatTimestamp(a.created_at)}
                    </p>
                </div>
                <div class="alert-actions">
                    <button class="acknowledge-btn" onclick="acknowledgeAlert(${a.id})">
                        ✓ Acknowledge
                    </button>
                </div>
            </div>
        `).join('');

    } catch (error) {
        console.error('Failed to load alerts:', error);
    }
}

async function acknowledgeAlert(alertId) {
    try {
        const response = await fetch(`${API_BASE}/alerts/acknowledge`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ alert_id: alertId })
        });

        if (response.ok) {
            // Remove from UI
            const alertEl = document.querySelector(`.alert-item[data-id="${alertId}"]`);
            if (alertEl) {
                alertEl.style.animation = 'slideOut 0.3s ease-out forwards';
                setTimeout(() => {
                    alertEl.remove();
                    loadStatistics(); // Update badge count
                }, 300);
            }
        }
    } catch (error) {
        console.error('Failed to acknowledge alert:', error);
    }
}

async function loadMetrics() {
    try {
        const response = await fetch(`${API_BASE}/metrics`);
        if (!response.ok) return;

        const data = await response.json();
        const metricsGrid = document.getElementById('metrics-grid');

        if (data.models.length === 0) {
            metricsGrid.innerHTML = `
                <div class="empty-state">
                    <span class="empty-icon">📈</span>
                    <p>Train models to see performance metrics</p>
                </div>
            `;
            return;
        }

        metricsGrid.innerHTML = data.models.map(m => `
            <div class="metric-card ${m.model_name === data.best_model ? 'best' : ''}">
                <h4>${formatModelName(m.model_name)}
                    ${m.model_name === data.best_model ? ' 🏆' : ''}
                </h4>
                <div class="metric-row">
                    <span class="metric-label">Accuracy</span>
                    <span class="metric-value">${(m.accuracy * 100).toFixed(2)}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Precision</span>
                    <span class="metric-value">${(m.precision * 100).toFixed(2)}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Recall</span>
                    <span class="metric-value">${(m.recall * 100).toFixed(2)}%</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">F1-Score</span>
                    <span class="metric-value">${(m.f1_score * 100).toFixed(2)}%</span>
                </div>
            </div>
        `).join('');

    } catch (error) {
        console.error('Failed to load metrics:', error);
    }
}

// ===== Utility Functions =====

function showError(message) {
    alert(message); // Simple error display - could be enhanced with toast notifications
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function formatModelName(name) {
    if (!name) return 'Unknown';
    return name
        .replace(/_/g, ' ')
        .replace(/\b\w/g, c => c.toUpperCase());
}

function formatTimestamp(timestamp) {
    if (!timestamp) return 'N/A';

    try {
        const date = new Date(timestamp);
        return date.toLocaleString();
    } catch {
        return timestamp;
    }
}

// Auto-refresh dashboard every 30 seconds
setInterval(loadDashboardData, 30000);
