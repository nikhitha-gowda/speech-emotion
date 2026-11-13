let mediaRecorder = null;
let audioChunks = [];
let recordedBlob = null;
let recordedMimeType = "";
let isRecording = false;
let selectedAudioFile = null;
let uploadedPreviewUrl = null;

const maxUploadBytes = Number(document.body.dataset.maxUploadBytes || 0);
const acceptedFormats = String(document.body.dataset.acceptedFormats || "")
    .split(",")
    .map((value) => value.trim().toLowerCase())
    .filter(Boolean);

const audioFileInput = document.getElementById("audioFile");
const uploadDropzone = document.getElementById("uploadDropzone");
const uploadBtn = document.getElementById("uploadBtn");
const uploadedAudio = document.getElementById("uploadedAudio");
const fileName = document.getElementById("fileName");
const fileMeta = document.getElementById("fileMeta");
const recordBtn = document.getElementById("recordBtn");
const recordIcon = document.getElementById("recordIcon");
const recordText = document.getElementById("recordText");
const recordingStatus = document.getElementById("recordingStatus");
const recordedAudio = document.getElementById("recordedAudio");
const analyzeRecordedBtn = document.getElementById("analyzeRecordedBtn");
const resultCard = document.getElementById("resultCard");
const loadingCard = document.getElementById("loadingCard");
const errorCard = document.getElementById("errorCard");
const errorMessage = document.getElementById("errorMessage");
const predictedEmotion = document.getElementById("predictedEmotion");
const confidenceScore = document.getElementById("confidenceScore");
const predictionNote = document.getElementById("predictionNote");
const emotionChart = document.getElementById("emotionChart");
const resultBadges = document.getElementById("resultBadges");
const rankedPredictions = document.getElementById("rankedPredictions");
const modelDisplayName = document.getElementById("modelDisplayName");
const performanceMeta = document.getElementById("performanceMeta");
const metricsEmpty = document.getElementById("metricsEmpty");
const performanceContent = document.getElementById("performanceContent");
const confusionMatrix = document.getElementById("confusionMatrix");
const classificationReportBody = document.getElementById("classificationReportBody");

const metricElements = {
    accuracy: document.getElementById("metricAccuracy"),
    balancedAccuracy: document.getElementById("metricBalancedAccuracy"),
    precision: document.getElementById("metricPrecision"),
    recall: document.getElementById("metricRecall"),
    f1: document.getElementById("metricF1"),
    validationAccuracy: document.getElementById("metricValidationAccuracy")
};

audioFileInput.addEventListener("change", handleFileSelection);
uploadBtn.addEventListener("click", async () => {
    if (!selectedAudioFile) {
        showError("Please select an audio file.");
        return;
    }

    await analyzeAudioFile(selectedAudioFile);
});

recordBtn.addEventListener("click", async () => {
    if (isRecording) {
        stopRecording();
        return;
    }

    await startRecording();
});

analyzeRecordedBtn.addEventListener("click", async () => {
    if (!recordedBlob) {
        showError("No recorded audio is available yet.");
        return;
    }

    setBusyState(true);
    recordingStatus.textContent = "Preparing recording for analysis";
    try {
        const wavBlob = await convertRecordingToWav(recordedBlob);
        if (maxUploadBytes && wavBlob.size > maxUploadBytes) {
            throw new Error(`The recording is too long. Maximum converted size is ${formatFileSize(maxUploadBytes)}.`);
        }
        const recordedFile = new File([wavBlob], "recording.wav", { type: "audio/wav" });
        await analyzeAudioFile(recordedFile);
    } catch (error) {
        showError(`Could not prepare the recording for analysis: ${error.message}`);
        setBusyState(false);
    } finally {
        recordingStatus.textContent = "Recording ready for analysis";
    }
});

["dragenter", "dragover"].forEach((eventName) => {
    uploadDropzone.addEventListener(eventName, handleDragOver);
});

["dragleave", "dragend", "drop"].forEach((eventName) => {
    uploadDropzone.addEventListener(eventName, clearDragState);
});

uploadDropzone.addEventListener("drop", handleFileDrop);

window.addEventListener("load", async () => {
    await loadDashboardState();
});

function handleFileSelection(event) {
    const file = event.target.files && event.target.files[0] ? event.target.files[0] : null;
    setSelectedAudioFile(file);
}

function handleDragOver(event) {
    event.preventDefault();
    uploadDropzone.classList.add("drag-active");
}

function clearDragState() {
    uploadDropzone.classList.remove("drag-active");
}

function handleFileDrop(event) {
    event.preventDefault();
    const file = event.dataTransfer && event.dataTransfer.files.length
        ? event.dataTransfer.files[0]
        : null;
    setSelectedAudioFile(file);
}

function setSelectedAudioFile(file) {
    resetFeedback();

    if (!file) {
        clearSelectedAudioFile();
        return;
    }

    const validationError = validateAudioFile(file);
    if (validationError) {
        clearSelectedAudioFile();
        showError(validationError);
        return;
    }

    selectedAudioFile = file;
    fileName.textContent = `Selected: ${file.name}`;
    fileMeta.textContent = `${formatFileSize(file.size)} | Loading preview`;
    uploadBtn.disabled = false;
    previewSelectedAudio(file);
}

function clearSelectedAudioFile() {
    selectedAudioFile = null;
    audioFileInput.value = "";
    fileName.textContent = "No file selected";
    fileMeta.textContent = "The selected clip will be previewed here before analysis.";
    uploadBtn.disabled = true;
    releaseUploadedPreview();
    uploadedAudio.pause();
    uploadedAudio.removeAttribute("src");
    uploadedAudio.load();
    setVisibility(uploadedAudio, false);
}

function previewSelectedAudio(file) {
    releaseUploadedPreview();
    uploadedPreviewUrl = URL.createObjectURL(file);
    uploadedAudio.src = uploadedPreviewUrl;
    uploadedAudio.load();
    setVisibility(uploadedAudio, true);

    uploadedAudio.onloadedmetadata = () => {
        const duration = Number.isFinite(uploadedAudio.duration)
            ? formatDuration(uploadedAudio.duration)
            : "Unknown duration";
        fileMeta.textContent = `${formatFileSize(file.size)} | ${duration}`;
    };

    uploadedAudio.onerror = () => {
        fileMeta.textContent = `${formatFileSize(file.size)} | Preview unavailable`;
    };
}

function releaseUploadedPreview() {
    if (uploadedPreviewUrl) {
        URL.revokeObjectURL(uploadedPreviewUrl);
        uploadedPreviewUrl = null;
    }
}

function validateAudioFile(file) {
    if (maxUploadBytes && file.size > maxUploadBytes) {
        return `File is too large. Maximum allowed size is ${formatFileSize(maxUploadBytes)}.`;
    }

    const extension = file.name.includes(".")
        ? file.name.split(".").pop().toLowerCase()
        : "";

    if (acceptedFormats.length && extension && !acceptedFormats.includes(extension)) {
        return `Unsupported file type. Use ${acceptedFormats.join(", ")}.`;
    }

    return "";
}

function setVisibility(element, visible) {
    element.classList.toggle("hidden", !visible);
}

function setBusyState(isBusyState) {
    uploadBtn.disabled = isBusyState || !selectedAudioFile;
    recordBtn.disabled = isBusyState;
    analyzeRecordedBtn.disabled = isBusyState || !recordedBlob;
}

function resetFeedback() {
    setVisibility(errorCard, false);
    setVisibility(loadingCard, false);
}

function showError(message) {
    errorMessage.textContent = message;
    setVisibility(loadingCard, false);
    setVisibility(errorCard, true);
    errorCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function getRecordingFormat() {
    if (!window.MediaRecorder || typeof MediaRecorder.isTypeSupported !== "function") {
        return null;
    }

    const options = [
        { mimeType: "audio/webm;codecs=opus", extension: "webm" },
        { mimeType: "audio/webm", extension: "webm" },
        { mimeType: "audio/ogg;codecs=opus", extension: "ogg" },
        { mimeType: "audio/ogg", extension: "ogg" },
        { mimeType: "audio/mp4", extension: "m4a" }
    ];

    return options.find((option) => MediaRecorder.isTypeSupported(option.mimeType)) || null;
}

async function startRecording() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showError("This browser does not expose microphone access.");
        return;
    }

    const recordingFormat = getRecordingFormat();
    if (!recordingFormat) {
        showError("This browser cannot record to an audio format supported by the backend.");
        return;
    }

    try {
        resetFeedback();
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        mediaRecorder = new MediaRecorder(stream, { mimeType: recordingFormat.mimeType });
        audioChunks = [];
        recordedMimeType = mediaRecorder.mimeType || recordingFormat.mimeType;
        recordedBlob = null;

        mediaRecorder.ondataavailable = (event) => {
            if (event.data.size > 0) {
                audioChunks.push(event.data);
            }
        };

        mediaRecorder.onstop = () => {
            recordedBlob = new Blob(audioChunks, { type: recordedMimeType });
            recordedAudio.src = URL.createObjectURL(recordedBlob);
            setVisibility(recordedAudio, true);
            setVisibility(analyzeRecordedBtn, true);
            analyzeRecordedBtn.disabled = false;
            recordingStatus.textContent = "Recording ready for analysis";
            stream.getTracks().forEach((track) => track.stop());
        };

        mediaRecorder.start();
        isRecording = true;
        recordBtn.classList.add("recording");
        recordIcon.textContent = "STOP";
        recordText.textContent = "Stop Recording";
        recordingStatus.textContent = "Recording in progress";
    } catch (error) {
        showError(`Error accessing microphone: ${error.message}`);
    }
}

async function convertRecordingToWav(blob) {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    const OfflineAudioContextClass = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    if (!AudioContextClass || !OfflineAudioContextClass) {
        throw new Error("This browser does not support audio conversion.");
    }

    const audioContext = new AudioContextClass();
    try {
        const inputBuffer = await audioContext.decodeAudioData(await blob.arrayBuffer());
        const sampleRate = 16000;
        const frameCount = Math.ceil(inputBuffer.duration * sampleRate);
        if (!frameCount) {
            throw new Error("The recording is empty.");
        }

        const offlineContext = new OfflineAudioContextClass(1, frameCount, sampleRate);
        const source = offlineContext.createBufferSource();
        source.buffer = inputBuffer;
        source.connect(offlineContext.destination);
        source.start();
        const monoBuffer = await offlineContext.startRendering();
        return encodeWav(monoBuffer.getChannelData(0), sampleRate);
    } finally {
        await audioContext.close();
    }
}

function encodeWav(samples, sampleRate) {
    const bytesPerSample = 2;
    const dataSize = samples.length * bytesPerSample;
    const buffer = new ArrayBuffer(44 + dataSize);
    const view = new DataView(buffer);
    const writeString = (offset, value) => {
        for (let index = 0; index < value.length; index += 1) {
            view.setUint8(offset + index, value.charCodeAt(index));
        }
    };

    writeString(0, "RIFF");
    view.setUint32(4, 36 + dataSize, true);
    writeString(8, "WAVE");
    writeString(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * bytesPerSample, true);
    view.setUint16(32, bytesPerSample, true);
    view.setUint16(34, bytesPerSample * 8, true);
    writeString(36, "data");
    view.setUint32(40, dataSize, true);

    const pcm = new Int16Array(buffer, 44);
    for (let index = 0; index < samples.length; index += 1) {
        const sample = Math.max(-1, Math.min(1, samples[index]));
        pcm[index] = sample < 0 ? sample * 0x8000 : sample * 0x7fff;
    }

    return new Blob([buffer], { type: "audio/wav" });
}

function stopRecording() {
    if (!mediaRecorder || !isRecording) {
        return;
    }

    mediaRecorder.stop();
    isRecording = false;
    recordBtn.classList.remove("recording");
    recordIcon.textContent = "REC";
    recordText.textContent = "Start Recording";
    recordingStatus.textContent = "Finishing recording";
}

async function analyzeAudioFile(file) {
    resetFeedback();
    setVisibility(resultCard, false);
    setVisibility(loadingCard, true);
    setBusyState(true);

    try {
        const formData = new FormData();
        formData.append("audio", file);

        const response = await fetch("/predict", {
            method: "POST",
            body: formData
        });
        const data = await response.json();

        if (!response.ok) {
            showError(data.error || "Error analyzing audio.");
            return;
        }

        displayResults(data);
    } catch (error) {
        showError(`Error: ${error.message}`);
    } finally {
        setVisibility(loadingCard, false);
        setBusyState(false);
    }
}

function displayResults(data) {
    predictedEmotion.textContent = formatLabel(data.predicted_emotion);
    confidenceScore.textContent = `Confidence: ${formatPercent(data.confidence)}`;
    predictionNote.textContent = buildPredictionNote(data);
    predictionNote.className = `prediction-note ${data.prediction_quality === "review" ? "review" : ""}`.trim();
    renderEmotionChart(data.all_emotions || {});
    renderResultBadges(data);
    renderRankedPredictions(data.ranked_predictions || []);
    setVisibility(resultCard, true);
    resultCard.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function buildPredictionNote(data) {
    const note = data.prediction_note || "Prediction summary is not available.";
    const segmentSummary = typeof data.segment_count === "number"
        ? ` ${data.segment_count} speech window${data.segment_count === 1 ? "" : "s"} analyzed.`
        : "";

    if (typeof data.top_two_margin !== "number" || Number.isNaN(data.top_two_margin)) {
        return `${note}${segmentSummary}`.trim();
    }

    return `${note}${segmentSummary} Margin to second choice: ${formatPercent(data.top_two_margin)}.`;
}

function renderEmotionChart(emotionScores) {
    emotionChart.innerHTML = "";

    const sortedScores = Object.entries(emotionScores).sort((left, right) => right[1] - left[1]);
    sortedScores.forEach(([emotion, probability]) => {
        const barRow = document.createElement("div");
        barRow.className = "emotion-bar";

        const label = document.createElement("div");
        label.className = "emotion-name";
        label.textContent = formatLabel(emotion);

        const barTrack = document.createElement("div");
        barTrack.className = "emotion-bar-track";

        const barFill = document.createElement("div");
        barFill.className = "emotion-bar-fill";
        barFill.style.width = `${Math.max(probability * 100, 4)}%`;
        barTrack.appendChild(barFill);

        const value = document.createElement("div");
        value.className = "emotion-percentage";
        value.textContent = formatPercent(probability);

        barRow.appendChild(label);
        barRow.appendChild(barTrack);
        barRow.appendChild(value);
        emotionChart.appendChild(barRow);
    });
}

function renderResultBadges(data) {
    resultBadges.innerHTML = "";

    const badges = [
        { label: "Clip", value: formatDuration(data.input_duration_seconds) },
        { label: "Speech", value: formatDuration(data.trimmed_duration_seconds) },
        { label: "Windows", value: String(data.segment_count || 0) },
        { label: "Window Size", value: formatDuration(data.segment_duration_seconds) },
        { label: "Status", value: formatLabel(data.prediction_quality || "stable") }
    ];

    if ((data.segments_available || 0) > (data.segments_sampled || 0)) {
        badges.push({
            label: "Sampling",
            value: `${data.segments_sampled}/${data.segments_available}`
        });
    }

    badges.forEach((badgeData) => {
        const badge = document.createElement("div");
        badge.className = "result-badge";
        badge.innerHTML = `
            <span>${badgeData.label}</span>
            <strong>${badgeData.value}</strong>
        `;
        resultBadges.appendChild(badge);
    });
}

function renderRankedPredictions(rows) {
    rankedPredictions.innerHTML = "";

    rows.slice(0, 4).forEach((rowData, index) => {
        const item = document.createElement("div");
        item.className = "ranked-item";
        item.innerHTML = `
            <span class="ranked-rank">#${index + 1}</span>
            <div class="ranked-copy">
                <strong>${formatLabel(rowData.emotion)}</strong>
                <span>${formatPercent(rowData.probability)}</span>
            </div>
        `;
        rankedPredictions.appendChild(item);
    });
}

async function loadDashboardState() {
    await Promise.all([loadHealth(), loadMetrics()]);
}

async function loadHealth() {
    try {
        const response = await fetch("/health");
        const data = await response.json();

        if (modelDisplayName && data.model_display_name) {
            modelDisplayName.textContent = data.model_display_name;
        }
    } catch (_error) {
        // Keep the current text when the health request is unavailable.
    }
}

async function loadMetrics() {
    try {
        const response = await fetch("/metrics");
        if (!response.ok) {
            throw new Error("Metrics not available");
        }

        const data = await response.json();
        renderPerformanceMetrics(data);
    } catch (_error) {
        performanceMeta.textContent = "Saved evaluation metrics are not available yet.";
        setVisibility(metricsEmpty, true);
        setVisibility(performanceContent, false);
    }
}

function renderPerformanceMetrics(data) {
    const testMetrics = data.test_metrics || {};
    const validationMetrics = data.validation_metrics || {};
    const dataset = data.dataset || {};
    const model = data.model || {};

    metricElements.accuracy.textContent = formatPercent(testMetrics.accuracy);
    metricElements.balancedAccuracy.textContent = formatPercent(testMetrics.balanced_accuracy);
    metricElements.precision.textContent = formatPercent(testMetrics.macro_precision);
    metricElements.recall.textContent = formatPercent(testMetrics.macro_recall);
    metricElements.f1.textContent = formatPercent(testMetrics.macro_f1);
    metricElements.validationAccuracy.textContent = formatPercent(validationMetrics.accuracy);

    const generatedAt = data.generated_at ? new Date(data.generated_at).toLocaleString() : "Unknown time";
    performanceMeta.textContent = `${model.display_name || "Model"} | ${dataset.test_samples || 0} test samples | Generated ${generatedAt}`;

    renderConfusionMatrix(data.confusion_matrix);
    renderClassificationReport(data.classification_report || []);

    setVisibility(metricsEmpty, false);
    setVisibility(performanceContent, true);
}

function renderConfusionMatrix(confusionData) {
    confusionMatrix.innerHTML = "";

    if (!confusionData || !confusionData.labels || !confusionData.counts || !confusionData.normalized) {
        confusionMatrix.textContent = "Confusion matrix data is not available.";
        return;
    }

    const table = document.createElement("table");
    table.className = "matrix-table";

    const thead = document.createElement("thead");
    const headerRow = document.createElement("tr");
    headerRow.appendChild(createTableCell("Actual / Predicted", "th"));
    confusionData.labels.forEach((label) => {
        headerRow.appendChild(createTableCell(formatLabel(label), "th"));
    });
    thead.appendChild(headerRow);

    const tbody = document.createElement("tbody");
    confusionData.labels.forEach((actualLabel, rowIndex) => {
        const row = document.createElement("tr");
        row.appendChild(createTableCell(formatLabel(actualLabel), "th"));

        confusionData.counts[rowIndex].forEach((count, columnIndex) => {
            const strength = confusionData.normalized[rowIndex][columnIndex];
            const cell = document.createElement("td");
            cell.className = "matrix-cell";
            if (rowIndex === columnIndex) {
                cell.classList.add("is-diagonal");
            }

            cell.style.backgroundColor = `rgba(47, 93, 142, ${0.12 + strength * 0.78})`;
            cell.style.color = strength > 0.45 ? "#eef5fc" : "#14283f";
            cell.innerHTML = `
                <span class="matrix-count">${count}</span>
                <span class="matrix-rate">${formatPercent(strength)}</span>
            `;
            row.appendChild(cell);
        });

        tbody.appendChild(row);
    });

    table.appendChild(thead);
    table.appendChild(tbody);
    confusionMatrix.appendChild(table);
}

function renderClassificationReport(rows) {
    classificationReportBody.innerHTML = "";

    rows.forEach((rowData) => {
        const row = document.createElement("tr");
        if (rowData.label.includes("avg")) {
            row.classList.add("summary-row");
        }

        row.innerHTML = `
            <td>${formatLabel(rowData.label)}</td>
            <td>${formatPercent(rowData.precision)}</td>
            <td>${formatPercent(rowData.recall)}</td>
            <td>${formatPercent(rowData.f1_score)}</td>
            <td>${rowData.support}</td>
        `;
        classificationReportBody.appendChild(row);
    });
}

function createTableCell(text, tagName) {
    const cell = document.createElement(tagName);
    cell.textContent = text;
    return cell;
}

function formatPercent(value) {
    if (typeof value !== "number" || Number.isNaN(value)) {
        return "-";
    }
    return `${(value * 100).toFixed(2)}%`;
}

function formatLabel(value) {
    return String(value)
        .replace(/_/g, " ")
        .replace(/\b\w/g, (char) => char.toUpperCase());
}

function formatDuration(value) {
    if (typeof value !== "number" || Number.isNaN(value) || value <= 0) {
        return "-";
    }

    if (value < 60) {
        return `${value.toFixed(1)}s`;
    }

    const minutes = Math.floor(value / 60);
    const seconds = value % 60;
    return `${minutes}m ${seconds.toFixed(1)}s`;
}

function formatFileSize(bytes) {
    if (!bytes || bytes < 1024) {
        return `${bytes || 0} B`;
    }

    if (bytes < 1024 * 1024) {
        return `${(bytes / 1024).toFixed(1)} KB`;
    }

    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
