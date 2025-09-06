/* global faceapi */
(async function () {
	const qs = new URLSearchParams(location.search);
	const action = qs.get('action') || 'recognize';
	const typedName = qs.get('name') || '';
	const modeEl = document.getElementById('mode');
	const hintEl = document.getElementById('hint');
	const statusEl = document.getElementById('status');
	const video = document.getElementById('video');
	const overlay = document.getElementById('overlay');
	const startBtn = document.getElementById('startBtn');
	const stopBtn = document.getElementById('stopBtn');

	modeEl.textContent = action === 'register' ? `Register: ${typedName}` : 'Recognize';

	const LOCAL_MODELS = '/models';
	const CDN_MODELS = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/';

	async function tryLoadModelsFrom(base) {
		await faceapi.nets.ssdMobilenetv1.loadFromUri(base);
		await faceapi.nets.faceLandmark68Net.loadFromUri(base);
		await faceapi.nets.faceRecognitionNet.loadFromUri(base);
	}

	async function loadModels() {
		try {
			await tryLoadModelsFrom(LOCAL_MODELS);
		} catch (e) {
			console.warn('Local models not found, falling back to CDN');
			await tryLoadModelsFrom(CDN_MODELS);
		}
	}

	async function setupCamera() {
		const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
		video.srcObject = stream;
		await video.play();
		overlay.width = video.videoWidth;
		overlay.height = video.videoHeight;
	}

	function stopCamera() {
		const s = video.srcObject;
		if (s) {
			for (const track of s.getTracks()) track.stop();
			video.srcObject = null;
		}
	}

	async function fetchFaces() {
		const res = await fetch('/api/faces');
		const data = await res.json();
		return data.faces || [];
	}

	function toFloat32(arr) {
		return new Float32Array(arr);
	}

	function labelDescriptors(faces) {
		return faces.map((f) => new faceapi.LabeledFaceDescriptors(String(f.name), [toFloat32(f.descriptor || f.descriptors?.[0] || [])]));
	}

	let running = false;
	let rafId = 0;

	async function start() {
		running = true;
		startBtn.disabled = true;
		stopBtn.disabled = false;
		const ctx = overlay.getContext('2d');
		const displaySize = { width: overlay.width, height: overlay.height };
		const labeled = action === 'recognize' ? labelDescriptors(await fetchFaces()) : [];
		const matcher = action === 'recognize' && labeled.length > 0 ? new faceapi.FaceMatcher(labeled, 0.45) : null;

		let collected = [];
		let frameCount = 0;
		const maxSamples = action === 'register' ? 10 : 300; // ~10 good samples for registration
		const minConfidence = 0.88;

		async function loop() {
			if (!running) return;
			frameCount++;
			const detections = await faceapi
				.detectAllFaces(video, new faceapi.SsdMobilenetv1Options({ minConfidence }))
				.withFaceLandmarks()
				.withFaceDescriptors();

			ctx.clearRect(0, 0, overlay.width, overlay.height);
			const resized = faceapi.resizeResults(detections, displaySize);
			faceapi.draw.drawDetections(overlay, resized);
			faceapi.draw.drawFaceLandmarks(overlay, resized);

			if (action === 'register') {
				if (detections.length === 1) {
					const d = detections[0];
					collected.push(Array.from(d.descriptor));
					statusEl.textContent = `Collecting samples: ${collected.length}/10`;
					if (collected.length >= 10) {
						const canvas = document.createElement('canvas');
						canvas.width = overlay.width;
						canvas.height = overlay.height;
						canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
						const imageBase64 = canvas.toDataURL('image/jpeg', 0.9);
						await fetch('/api/register', {
							method: 'POST',
							headers: { 'Content-Type': 'application/json' },
							body: JSON.stringify({ name: typedName, descriptor: collected[0], samples: collected, imageBase64 })
						});
						statusEl.textContent = 'Registered successfully. You may close this tab.';
						stop();
						return;
					}
				} else if (detections.length > 1) {
					statusEl.textContent = 'Multiple faces detected. Please ensure only one face is visible.';
				}
			}

			if (action === 'recognize') {
				if (matcher && detections.length > 0) {
					let bestLabel = 'unknown';
					let bestDistance = 1;
					for (const det of detections) {
						const best = matcher.findBestMatch(det.descriptor);
						if (best.distance < bestDistance) {
							bestDistance = best.distance;
							bestLabel = best.label;
						}
					}
					statusEl.textContent = bestLabel === 'unknown' ? 'Not confident yet…' : `Recognized: ${bestLabel} (distance ${bestDistance.toFixed(3)})`;
					if (bestLabel !== 'unknown' && bestDistance < 0.48) {
						await fetch('/api/result', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: bestLabel, distance: bestDistance }) });
						stop();
						return;
					}
				}
			}

			rafId = requestAnimationFrame(loop);
		}

		rafId = requestAnimationFrame(loop);
	}

	function stop() {
		running = false;
		startBtn.disabled = false;
		stopBtn.disabled = true;
		if (rafId) cancelAnimationFrame(rafId);
		stopCamera();
	}

	startBtn.addEventListener('click', () => start());
	stopBtn.addEventListener('click', () => stop());

	try {
		hintEl.textContent = 'Loading models…';
		await loadModels();
		hintEl.textContent = 'Starting camera…';
		await setupCamera();
		hintEl.textContent = 'Ready.';
		startBtn.disabled = false;
		// auto-start for convenience
		start();
	} catch (e) {
		console.error(e);
		statusEl.textContent = String(e.message || e);
	}
})();


