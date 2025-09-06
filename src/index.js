import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import open from 'open';
import inquirer from 'inquirer';
import fs from 'fs';
import https from 'https';
import { Low } from 'lowdb';
import { JSONFile } from 'lowdb/node';
import { nanoid } from 'nanoid';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const DATA_DIR = path.join(__dirname, '..', 'data');
const PUBLIC_DIR = path.join(__dirname, '..', 'public');
const MODELS_DIR = path.join(PUBLIC_DIR, 'models');
const DB_FILE = path.join(DATA_DIR, 'face.json');

async function ensureDirs() {
	for (const dir of [DATA_DIR, PUBLIC_DIR, MODELS_DIR]) {
		if (!fs.existsSync(dir)) {
			fs.mkdirSync(dir, { recursive: true });
		}
	}
}

async function prepareDb() {
	await ensureDirs();
	const adapter = new JSONFile(DB_FILE);
	const db = new Low(adapter, { faces: [] });
	await db.read();
	if (!db.data) db.data = { faces: [] };
	await db.write();
	return db;
}

const modelFiles = [
	'ssd_mobilenetv1_model-weights_manifest.json',
	'ssd_mobilenetv1_model-shard1',
	'face_landmark_68_model-weights_manifest.json',
	'face_landmark_68_model-shard1',
	'face_recognition_model-weights_manifest.json',
	'face_recognition_model-shard1'
];

function download(url, dest) {
	return new Promise((resolve, reject) => {
		const file = fs.createWriteStream(dest);
		https.get(url, (res) => {
			if (res.statusCode && res.statusCode >= 300 && res.statusCode < 400 && res.headers.location) {
				// handle redirects
				return https.get(res.headers.location, (res2) => res2.pipe(file));
			}
			if (res.statusCode !== 200) {
				file.close();
				fs.rmSync(dest, { force: true });
				return reject(new Error(`Failed to download ${url}: ${res.statusCode}`));
			}
			res.pipe(file);
			file.on('finish', () => file.close(resolve));
		}).on('error', (err) => {
			file.close();
			fs.rmSync(dest, { force: true });
			reject(err);
		});
	});
}

async function ensureModels() {
	await ensureDirs();
	const base = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/';
	for (const f of modelFiles) {
		const dest = path.join(MODELS_DIR, f);
		if (!fs.existsSync(dest)) {
			console.log(`Downloading model: ${f}`);
			await download(base + f, dest);
		}
	}
}

function cosineSimilarity(a, b) {
	let dot = 0;
	let aMag = 0;
	let bMag = 0;
	for (let i = 0; i < a.length; i++) {
		dot += a[i] * b[i];
		aMag += a[i] * a[i];
		bMag += b[i] * b[i];
	}
	return dot / (Math.sqrt(aMag) * Math.sqrt(bMag));
}

function euclideanDistance(a, b) {
	let sum = 0;
	for (let i = 0; i < a.length; i++) {
		const d = a[i] - b[i];
		sum += d * d;
	}
	return Math.sqrt(sum);
}

function averageDescriptors(descriptorList) {
	if (!descriptorList || descriptorList.length === 0) return [];
	const len = descriptorList[0].length;
	const out = new Array(len).fill(0);
	for (const d of descriptorList) {
		for (let i = 0; i < len; i++) out[i] += d[i];
	}
	for (let i = 0; i < len; i++) out[i] /= descriptorList.length;
	return out;
}

async function main() {
	const db = await prepareDb();
	await ensureModels();

	const app = express();
	app.use(express.json({ limit: '25mb' }));
	app.use(express.static(PUBLIC_DIR));

	// Shared state to coordinate CLI awaiting page results
	let pending = { action: null, resolve: null };

	app.get('/api/faces', async (_req, res) => {
		await db.read();
		res.json({ faces: db.data.faces || [] });
	});

	app.post('/api/register', async (req, res) => {
		try {
			const { name, descriptor, samples, imageBase64 } = req.body || {};
			if (!name || !descriptor || !Array.isArray(descriptor) || descriptor.length === 0) {
				return res.status(400).json({ ok: false, error: 'Invalid payload' });
			}
			await db.read();
			db.data.faces ||= [];
			const existing = db.data.faces.find((f) => f.name.toLowerCase() === String(name).toLowerCase());
			if (!existing) {
				db.data.faces.push({
					id: nanoid(),
					name,
					descriptor,
					descriptors: Array.isArray(samples) ? samples : [descriptor],
					imageBase64: imageBase64 || null,
					createdAt: new Date().toISOString(),
					updatedAt: new Date().toISOString()
				});
			} else {
				const list = existing.descriptors || [];
				if (Array.isArray(samples) && samples.length > 0) list.push(...samples);
				else list.push(descriptor);
				existing.descriptors = list.slice(-20); // cap history
				existing.descriptor = averageDescriptors(existing.descriptors);
				if (imageBase64) existing.imageBase64 = imageBase64;
				existing.updatedAt = new Date().toISOString();
			}
			await db.write();
			res.json({ ok: true });
			if (pending.action === 'register' && typeof pending.resolve === 'function') {
				pending.resolve({ type: 'register', name });
				pending = { action: null, resolve: null };
			}
		} catch (e) {
			res.status(500).json({ ok: false, error: e?.message || 'Server error' });
		}
	});

	app.post('/api/result', async (req, res) => {
		const { name, distance, label } = req.body || {};
		res.json({ ok: true });
		if (pending.action === 'recognize' && typeof pending.resolve === 'function') {
			pending.resolve({ type: 'recognize', name: name || label || 'unknown', distance });
			pending = { action: null, resolve: null };
		}
	});

	const server = app.listen(3000, () => {
		console.log('Local server at http://localhost:3000');
	});

	function waitFor(action) {
		return new Promise((resolve) => {
			pending = { action, resolve };
		});
	}

	async function shutdown() {
		await new Promise((r) => server.close(r));
	}

	const { choice } = await inquirer.prompt([
		{
			type: 'list',
			name: 'choice',
			message: 'What do you want to do?',
			choices: [
				{ name: 'Register (type your name)', value: 'register' },
				{ name: 'Get recognised', value: 'recognize' }
			]
		}
	]);

	if (choice === 'register') {
		const { name } = await inquirer.prompt([
			{ type: 'input', name: 'name', message: 'Enter your name:', validate: (v) => v && v.trim().length >= 2 || 'Please type at least 2 characters' }
		]);
		const url = `http://localhost:3000/capture.html?action=register&name=${encodeURIComponent(name)}`;
		await open(url);
		console.log('Please switch to the opened browser tab and scan your face...');
		const result = await waitFor('register');
		console.log(`Registered: ${name}`);
		await shutdown();
		return;
	}

	if (choice === 'recognize') {
		const url = 'http://localhost:3000/capture.html?action=recognize';
		await open(url);
		console.log('Please switch to the opened browser tab and scan your face...');
		const result = await waitFor('recognize');
		if (!result || !result.name || result.name.toLowerCase().includes('unknown')) {
			console.log('Could not confidently recognize the face.');
		} else {
			console.log(`Recognized as: ${result.name}`);
		}
		await shutdown();
		return;
	}
}

main().catch((err) => {
	console.error(err);
	process.exit(1);
});


