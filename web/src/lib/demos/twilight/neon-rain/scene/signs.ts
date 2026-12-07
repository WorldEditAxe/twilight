// Every sign in the street is drawn here, once, on a 2D canvas with the system's Japanese fonts, and packed into one
// atlas texture: light boxes, neon tubing, LED tickers, billboards, lanterns, shop curtains, posters, the labels of
// what stands on the shelves, and the paint on the road. (What used to be pictures of things - shelves seen through
// shop windows, the fronts of drinks machines, the train's lit windows - is built now: scene/buildings.ts, props.ts.)
//
// The words are ordinary street vocabulary (居酒屋 pub, ラーメン ramen, 薬 pharmacy ...) with a few from the future
// (義体修理 prosthetics repair, 電脳 cyberbrain, 記憶屋 memory dealer).

import { rng } from './mesh';

export type SignKind =
	| 'vertical' | 'horizontal' | 'neonV' | 'neonH' | 'billboard' | 'vending' | 'lantern' | 'noren' | 'poster' | 'plate'
	| 'led' | 'holo' | 'shop' | 'trainwin' | 'paint' | 'directory' | 'awning' | 'screen' | 'label' | 'number' | 'notice';

export interface Sign {
	kind: SignKind;
	/** Atlas rectangle in UV: x, y, width, height. */
	rect: [number, number, number, number];
	/** Width over height. */
	aspect: number;
	/** Mean colour, linear, 0..1 (what the sign lights the street with). */
	color: [number, number, number];
}

export interface SignAtlas {
	width: number;
	height: number;
	/** RGBA8 (sRGB) mip levels, level 0 first. */
	levels: Uint8Array[];
	signs: Sign[];
	of: Record<SignKind, Sign[]>;
}

const GOTHIC = '"Hiragino Sans","Hiragino Kaku Gothic ProN","Yu Gothic","Meiryo","Noto Sans CJK JP","Noto Sans JP","IPAPGothic","IPAGothic","WenQuanYi Zen Hei",sans-serif';
const MINCHO = '"Hiragino Mincho ProN","Yu Mincho","Noto Serif CJK JP","Noto Serif JP","IPAPMincho","IPAMincho","Hiragino Sans","IPAPGothic",serif';

const SHOPS = [
	'居酒屋', 'ラーメン', 'カラオケ', '焼鳥', '寿司', 'スナック', '麻雀', '喫茶', 'ホテル', 'サウナ', '中華料理', '餃子', '立ち飲み', '串カツ',
	'焼肉', 'そば', 'うどん', 'たばこ', 'ゲーム', 'パチンコ', '大衆酒場', '深夜食堂', '純喫茶', 'レコード', '古着', '整体', '歯科', '漢方',
	'ダーツ', 'ビリヤード', '漫画喫茶', 'カプセルホテル', '占い', '質屋', '電気', '薬局', '銭湯', '酒場', 'おでん', '天ぷら', 'とんかつ', 'カレー',
	'義体修理', '電脳街', '記憶屋', '人工臓器', 'ドローン便', '合成肉', '神経接続', '機械改造', '仮想遊戯', '量子占い', '電子部品', '闇市'
];
const NAMES = ['月光', '紫', '雨宿り', '龍', 'とり吉', '夜桜', '蓮', '銀河', '赤提灯', '八番', '九龍', '新宿', '東雲', '白虎', '鶴亀', '福寿', '一番', '黒猫', '花園', '極楽', '梟', '煙', '零', '朧', '雫'];
const SMALL = ['営業中', '24時間', '生ビール', 'ハイボール', '地下1階', '2F', '3F', '4F', '5F', 'B1', '会員制', '年中無休', '深夜営業', '個室あり', '飲み放題', '朝5時まで', '満席', '空席あり', '入口', '→', '←'];
const ROMAJI = ['BAR', 'KARAOKE', 'RAMEN', 'HOTEL', 'SAUNA', 'CLUB', 'SNACK', 'OPEN', 'IZAKAYA', 'CYBER', 'NEO TOKYO', 'DARTS', 'LIVE', 'SAKE', 'MAHJONG', '24H'];
const TICKER = ['本日 生ビール半額 ', '雨天につき足元にご注意ください ', '終電 0時42分 ', 'ドローン配送 最短3分 ', '義体メンテナンス 予約不要 ', '大気汚染指数 87 ', 'NEO TOKYO 降水確率 100% ', '深夜料金 22時より '];

const BOX_STYLES: [string, string, string][] = [
	// background, text, accent
	['#d3151b', '#ffffff', '#ffe36b'], ['#ffd21f', '#17130c', '#d3151b'], ['#f6f1e6', '#16130f', '#d3151b'], ['#0d49c9', '#ffffff', '#ffe36b'],
	['#0a8a45', '#ffffff', '#fff4a8'], ['#ff4b96', '#ffffff', '#fff4a8'], ['#111111', '#ffd21f', '#ff3b30'], ['#ff7a12', '#ffffff', '#1a1208'],
	['#f6f1e6', '#0d49c9', '#d3151b'], ['#7a16c9', '#ffffff', '#6ff7ff'], ['#06a7b5', '#ffffff', '#ffe36b'], ['#f6f1e6', '#d3151b', '#16130f'],
	['#151a2e', '#6ff7ff', '#ff4b96'], ['#b90f3b', '#ffe9c2', '#ffd21f']
];
const NEON = ['#ff2a6d', '#05d9e8', '#ff9f1c', '#f72585', '#b14cff', '#4cc9f0', '#39ff14', '#ffe600', '#ff3b30', '#fff1dc', '#ff5fd2', '#00ffc8'];

type Ctx = CanvasRenderingContext2D;
type Draw = (g: Ctx, w: number, h: number) => void;

export function buildSignAtlas(seed = 7, size = 4096, tall = 6400): SignAtlas {
	const random = rng(seed);
	const pick = <T>(list: readonly T[]): T => list[Math.floor(random() * list.length)];
	const canvas = document.createElement('canvas');
	canvas.width = size;
	canvas.height = tall;
	const g = canvas.getContext('2d', { willReadFrequently: true })!;
	g.fillStyle = '#000';
	g.fillRect(0, 0, size, tall);

	// -- packing: shelves, tallest first --------------------------------------------------------------------------------
	const wanted: { kind: SignKind; w: number; h: number; draw: Draw; clear?: boolean }[] = [];
	const want = (kind: SignKind, w: number, h: number, draw: Draw, clear = false) => wanted.push({ kind, w, h, draw, clear });

	// -- drawing helpers ------------------------------------------------------------------------------------------------
	const font = (px: number, face = GOTHIC, weight = 800) => `${weight} ${Math.round(px)}px ${face}`;
	/** Text on one line, centred at (x, y), squeezed to `maxWidth`. */
	const line = (c: Ctx, text: string, x: number, y: number, px: number, maxWidth: number, face = GOTHIC, weight = 800) => {
		c.font = font(px, face, weight);
		c.textAlign = 'center';
		c.textBaseline = 'middle';
		const width = c.measureText(text).width;
		c.save();
		c.translate(x, y);
		if (width > maxWidth) c.scale(maxWidth / width, 1);
		c.fillText(text, 0, 0);
		c.restore();
	};
	const strokeLine = (c: Ctx, text: string, x: number, y: number, px: number, maxWidth: number, face = GOTHIC) => {
		c.font = font(px, face, 700);
		c.textAlign = 'center';
		c.textBaseline = 'middle';
		const width = c.measureText(text).width;
		c.save();
		c.translate(x, y);
		if (width > maxWidth) c.scale(maxWidth / width, 1);
		c.strokeText(text, 0, 0);
		c.restore();
	};
	/** Text written top to bottom in the box (x, y, w, h): one glyph per cell; the long-vowel bar turns with the writing. */
	const column = (c: Ctx, text: string, x: number, y: number, w: number, h: number, face = GOTHIC, stroke = false) => {
		const chars = [...text];
		const cell = Math.min(w, h / chars.length);
		const top = y + (h - cell * chars.length) / 2;
		c.font = font(cell * 0.92, face, stroke ? 700 : 800);
		c.textAlign = 'center';
		c.textBaseline = 'middle';
		chars.forEach((ch, i) => {
			c.save();
			c.translate(x + w / 2, top + cell * (i + 0.5));
			if (ch === 'ー' || ch === '→' || ch === '←' || ch === '-') c.rotate(Math.PI / 2);
			if (stroke) c.strokeText(ch, 0, 0); else c.fillText(ch, 0, 0);
			c.restore();
		});
	};
	/** The uneven glow of a box lit by tubes behind its face: brighter in bands, darker at the edges. */
	const backlight = (c: Ctx, w: number, h: number, vertical: boolean) => {
		const grad = vertical ? c.createLinearGradient(0, 0, w, 0) : c.createLinearGradient(0, 0, 0, h);
		grad.addColorStop(0, 'rgba(0,0,0,0.38)');
		grad.addColorStop(0.18, 'rgba(0,0,0,0.04)');
		grad.addColorStop(0.5, 'rgba(255,255,255,0.10)');
		grad.addColorStop(0.82, 'rgba(0,0,0,0.04)');
		grad.addColorStop(1, 'rgba(0,0,0,0.38)');
		c.fillStyle = grad;
		c.fillRect(0, 0, w, h);
		// Dirt that years of rain left on the face.
		for (let i = 0; i < 22; i++) {
			c.fillStyle = `rgba(0,0,0,${0.03 + random() * 0.06})`;
			const x = random() * w, len = h * (0.1 + random() * 0.5);
			c.fillRect(x, 0, 1 + random() * 3, len);
		}
		c.strokeStyle = 'rgba(0,0,0,0.75)';
		c.lineWidth = Math.max(3, Math.min(w, h) * 0.03);
		c.strokeRect(0, 0, w, h);
	};
	const glow = (c: Ctx, color: string, blur: number, drawIt: () => void) => {
		c.save();
		c.shadowColor = color;
		c.shadowBlur = blur;
		c.strokeStyle = color;
		c.fillStyle = color;
		drawIt();
		drawIt();
		// The hot core of the tube.
		c.shadowBlur = blur * 0.25;
		c.strokeStyle = '#ffffff';
		c.globalAlpha = 0.75;
		c.lineWidth *= 0.34;
		drawIt();
		c.restore();
	};
	const roundRect = (c: Ctx, x: number, y: number, w: number, h: number, r: number) => {
		c.beginPath();
		c.roundRect(x, y, w, h, r);
	};
	const shopName = () => (random() < 0.55 ? pick(SHOPS) : random() < 0.5 ? `${pick(['バー', 'スナック', '酒場', '麺屋', 'クラブ', '喫茶'])}${pick(NAMES)}` : `${pick(NAMES)}${pick(['亭', '屋', '軒', '楼', '堂', '庵'])}`);

	// -- vertical light boxes (the blade signs that stick out over the street) -------------------------------------------
	for (let i = 0; i < 36; i++) {
		const [bg, fg, accent] = BOX_STYLES[i % BOX_STYLES.length];
		const name = shopName();
		want('vertical', 160, 640, (c, w, h) => {
			c.fillStyle = bg;
			c.fillRect(0, 0, w, h);
			const head = random() < 0.6, foot = random() < 0.7;
			let top = 14, bottom = h - 14;
			if (head) {
				c.fillStyle = accent;
				c.fillRect(8, 8, w - 16, 74);
				c.fillStyle = bg === '#111111' ? '#111' : bg;
				line(c, pick(SMALL), w / 2, 46, 40, w - 30);
				top = 94;
			}
			if (foot) {
				c.fillStyle = fg;
				const kind = random();
				if (kind < 0.4) { c.beginPath(); c.arc(w / 2, h - 56, 40, 0, 7); c.fill(); c.fillStyle = bg; line(c, pick(['酒', '麺', '湯', '薬', '遊', '宿', '電', '夜']), w / 2, h - 54, 52, 70, MINCHO); }
				else if (kind < 0.75) line(c, pick(ROMAJI), w / 2, h - 44, 34, w - 24);
				else { c.fillStyle = accent; line(c, pick(['2F', '3F', 'B1', '4F', '5F', '→']), w / 2, h - 50, 64, w - 30); }
				bottom = h - 104;
			}
			c.fillStyle = fg;
			column(c, name, 14, top, w - 28, bottom - top, random() < 0.3 ? MINCHO : GOTHIC);
			backlight(c, w, h, true);
		});
	}
	// -- horizontal light boxes (over shop fronts) ------------------------------------------------------------------------
	for (let i = 0; i < 26; i++) {
		const [bg, fg, accent] = BOX_STYLES[(i * 5 + 3) % BOX_STYLES.length];
		const name = shopName();
		want('horizontal', 640, 160, (c, w, h) => {
			c.fillStyle = bg;
			c.fillRect(0, 0, w, h);
			const side = random();
			let x0 = 20, x1 = w - 20;
			if (side < 0.45) {
				c.fillStyle = accent;
				c.fillRect(10, 10, 140, h - 20);
				c.fillStyle = bg;
				column(c, pick(['酒', '麺', '宿', '遊', '食', '湯']), 20, 16, 120, h - 32, MINCHO);
				x0 = 164;
			} else if (side < 0.7) {
				c.fillStyle = accent;
				line(c, pick(SMALL), w - 90, h / 2, 34, 150);
				x1 = w - 176;
			}
			c.fillStyle = fg;
			line(c, name, (x0 + x1) / 2, h * 0.44, 96, x1 - x0, random() < 0.3 ? MINCHO : GOTHIC);
			c.fillStyle = accent === bg ? fg : accent;
			line(c, pick(ROMAJI) + '  ' + pick(ROMAJI), (x0 + x1) / 2, h - 24, 22, x1 - x0, GOTHIC, 700);
			backlight(c, w, h, false);
		});
	}
	// -- neon tubing on dark boards ------------------------------------------------------------------------------------------
	for (let i = 0; i < 14; i++) {
		const a = NEON[i % NEON.length], b = NEON[(i * 7 + 3) % NEON.length];
		const name = random() < 0.5 ? pick(SHOPS) : pick(NAMES);
		want('neonV', 160, 640, (c, w, h) => {
			c.fillStyle = '#07070a';
			c.fillRect(0, 0, w, h);
			c.lineWidth = 5;
			glow(c, b, 22, () => { roundRect(c, 12, 12, w - 24, h - 24, 18); c.stroke(); });
			c.lineWidth = 6;
			c.lineJoin = 'round';
			glow(c, a, 26, () => column(c, name, 26, 34, w - 52, h - 68, GOTHIC, true));
		});
	}
	for (let i = 0; i < 10; i++) {
		const a = NEON[(i * 3 + 1) % NEON.length], b = NEON[(i * 5 + 4) % NEON.length];
		const name = random() < 0.5 ? pick(ROMAJI) : pick(SHOPS);
		want('neonH', 512, 192, (c, w, h) => {
			c.fillStyle = '#07070a';
			c.fillRect(0, 0, w, h);
			c.lineWidth = 5;
			glow(c, b, 22, () => { roundRect(c, 12, 12, w - 24, h - 24, 26); c.stroke(); });
			c.lineWidth = 6;
			c.lineJoin = 'round';
			glow(c, a, 26, () => strokeLine(c, name, w / 2, h / 2 + 4, 112, w - 70));
		});
	}
	// -- directory boards: one plate per tenant, floor by floor ---------------------------------------------------------------
	for (let i = 0; i < 6; i++) {
		want('directory', 192, 640, (c, w, h) => {
			c.fillStyle = '#0b0b0d';
			c.fillRect(0, 0, w, h);
			const rows = 7 + Math.floor(random() * 3), rh = (h - 12) / rows;
			for (let r = 0; r < rows; r++) {
				const [bg, fg, accent] = pick(BOX_STYLES);
				const y = 6 + r * rh;
				c.fillStyle = bg;
				c.fillRect(6, y + 3, w - 12, rh - 6);
				c.fillStyle = accent;
				c.fillRect(6, y + 3, 40, rh - 6);
				c.fillStyle = bg;
				line(c, `${rows - r}F`, 26, y + rh / 2, 22, 34);
				c.fillStyle = fg;
				line(c, shopName(), 46 + (w - 52) / 2, y + rh / 2, rh * 0.5, w - 62, random() < 0.3 ? MINCHO : GOTHIC);
				if (random() < 0.15) { c.fillStyle = 'rgba(0,0,0,0.8)'; c.fillRect(6, y + 3, w - 12, rh - 6); }   // a dead plate
			}
		});
	}
	// -- small plates ------------------------------------------------------------------------------------------------------------
	for (let i = 0; i < 16; i++) {
		const [bg, fg] = BOX_STYLES[(i * 3) % BOX_STYLES.length];
		want('plate', 256, 128, (c, w, h) => {
			c.fillStyle = bg;
			c.fillRect(0, 0, w, h);
			c.fillStyle = fg;
			line(c, random() < 0.5 ? pick(SMALL) : pick(SHOPS), w / 2, h / 2 + 2, 76, w - 26);
			backlight(c, w, h, false);
		});
	}
	// -- billboards -------------------------------------------------------------------------------------------------------------
	for (let i = 0; i < 8; i++) {
		const a = NEON[(i * 5) % NEON.length], b = NEON[(i * 3 + 2) % NEON.length];
		want('billboard', 512, 512, (c, w, h) => {
			const grad = c.createLinearGradient(0, 0, w, h);
			grad.addColorStop(0, i % 3 === 0 ? '#0a0a12' : a);
			grad.addColorStop(1, i % 3 === 0 ? '#1a1030' : b);
			c.fillStyle = grad;
			c.fillRect(0, 0, w, h);
			const style = i % 5;
			if (style === 0) {            // a rising sun of stripes
				c.save(); c.translate(w * 0.5, h * 0.62);
				for (let k = 0; k < 16; k++) { c.rotate(Math.PI / 8); c.fillStyle = k % 2 ? 'rgba(255,255,255,0.14)' : 'rgba(255,255,255,0)'; c.beginPath(); c.moveTo(0, 0); c.lineTo(w, -70); c.lineTo(w, 70); c.fill(); }
				c.restore();
				c.fillStyle = '#fff'; c.beginPath(); c.arc(w / 2, h * 0.62, 120, 0, 7); c.fill();
				c.fillStyle = b; line(c, pick(['電脳', '義体', '未来', '東京']), w / 2, h * 0.63, 130, 220, MINCHO);
			} else if (style === 1) {     // a drink can
				c.fillStyle = 'rgba(255,255,255,0.92)'; roundRect(c, w * 0.62, h * 0.18, 130, 300, 22); c.fill();
				c.fillStyle = a; c.fillRect(w * 0.62, h * 0.36, 130, 110);
				c.fillStyle = '#fff'; c.save(); c.translate(w * 0.62 + 65, h * 0.36 + 55); c.rotate(-Math.PI / 2); line(c, 'ネオ', 0, 0, 70, 104); c.restore();
				c.fillStyle = '#fff'; column(c, pick(['爽快', '刺激', '覚醒', '強炭酸']), 40, 40, 190, 330, GOTHIC);
			} else if (style === 2) {     // circuit lines
				c.strokeStyle = 'rgba(255,255,255,0.35)'; c.lineWidth = 3;
				for (let k = 0; k < 22; k++) { let x = random() * w, y = random() * h; c.beginPath(); c.moveTo(x, y); for (let s = 0; s < 4; s++) { if (s % 2) y += (random() - 0.5) * 220; else x += (random() - 0.5) * 220; c.lineTo(x, y); } c.stroke(); c.fillStyle = '#fff'; c.fillRect(x - 5, y - 5, 10, 10); }
				c.fillStyle = '#fff'; line(c, pick(['神経接続', '電脳化', '記憶拡張']), w / 2, h * 0.42, 110, w - 60);
			} else if (style === 3) {     // big single kanji
				c.fillStyle = 'rgba(0,0,0,0.25)'; c.fillRect(30, 30, w - 60, h - 60);
				c.fillStyle = '#fff'; line(c, pick(['夢', '龍', '夜', '雨', '鬼', '月']), w / 2, h * 0.44, 330, w - 80, MINCHO);
			} else {                      // concentric rings
				for (let k = 7; k > 0; k--) { c.fillStyle = k % 2 ? a : '#fff'; c.beginPath(); c.arc(w * 0.3, h * 0.4, k * 34, 0, 7); c.fill(); }
				c.fillStyle = '#fff'; column(c, pick(['合成肉', '量子占い', 'ドローン便']), w * 0.66, 40, 130, h - 170);
			}
			c.fillStyle = '#fff';
			line(c, pick(TICKER).trim(), w / 2, h - 86, 40, w - 50);
			c.fillStyle = 'rgba(255,255,255,0.8)';
			line(c, pick(ROMAJI) + ' ' + pick(ROMAJI) + ' ' + pick(ROMAJI), w / 2, h - 38, 26, w - 50, GOTHIC, 700);
		});
	}
	// -- moving LED screens (the shader scrolls and pixelates them) ---------------------------------------------------------------
	for (let i = 0; i < 3; i++) {
		want('screen', 384, 384, (c, w, h) => {
			const grad = c.createLinearGradient(0, 0, 0, h);
			grad.addColorStop(0, NEON[(i * 4 + 1) % NEON.length]);
			grad.addColorStop(0.5, '#120a2a');
			grad.addColorStop(1, NEON[(i * 4 + 6) % NEON.length]);
			c.fillStyle = grad;
			c.fillRect(0, 0, w, h);
			for (let k = 0; k < 9; k++) { c.fillStyle = `rgba(255,255,255,${0.05 + random() * 0.2})`; c.beginPath(); c.arc(random() * w, random() * h, 30 + random() * 120, 0, 7); c.fill(); }
			c.fillStyle = '#fff';
			line(c, pick(['ネオ東京', '電脳', '未来', '義体']), w / 2, h * 0.3, 120, w - 40);
			line(c, pick(SHOPS), w / 2, h * 0.7, 120, w - 40, MINCHO);
		});
	}
	// -- LED tickers: amber, red or green dots on black ------------------------------------------------------------------------
	TICKER.slice(0, 6).forEach((text, i) => want('led', 1024, 64, (c, w, h) => {
		c.fillStyle = '#020202';
		c.fillRect(0, 0, w, h);
		c.fillStyle = ['#ffb000', '#ff3020', '#30ff50', '#ffffff'][i % 4];
		c.font = font(50);
		c.textAlign = 'left';
		c.textBaseline = 'middle';
		const full = text + text + text;
		c.fillText(full, 4, h / 2 + 2, w * 3);
	}));
	// -- holograms: light with no board behind it (alpha is their density) ------------------------------------------------------
	for (let i = 0; i < 6; i++) {
		const a = ['#3df5ff', '#ff4fd8', '#7dffb0', '#ffd75a', '#3df5ff', '#ff6a3d'][i];
		want('holo', 384, 512, (c, w, h) => {
			c.clearRect(0, 0, w, h);
			c.strokeStyle = a; c.fillStyle = a; c.lineWidth = 4;
			c.shadowColor = a; c.shadowBlur = 18;
			if (i % 3 === 0) { for (let k = 0; k < 5; k++) { c.beginPath(); c.ellipse(w / 2, h * 0.3, 130, 130 * Math.abs(Math.cos(k * 0.63)), k * 0.63, 0, 7); c.stroke(); } }
			else if (i % 3 === 1) { for (let k = 0; k < 7; k++) { c.beginPath(); c.moveTo(w / 2, 50); c.lineTo(60 + k * 44, h * 0.55); c.stroke(); c.strokeRect(60 + k * 44 - 8, h * 0.55, 16, 16); } c.strokeRect(w / 2 - 60, 30, 120, 40); }
			else { c.beginPath(); for (let k = 0; k <= 6; k++) { const an = (k / 6) * Math.PI * 2; c.lineTo(w / 2 + Math.cos(an) * 130, h * 0.3 + Math.sin(an) * 130); } c.stroke(); c.beginPath(); c.arc(w / 2, h * 0.3, 70, 0, 7); c.stroke(); line(c, '電', w / 2, h * 0.31, 90, 120); }
			column(c, pick(['義体修理', '記憶屋', '電脳街', '仮想遊戯', 'ネオ東京', '神経接続']), w / 2 - 60, h * 0.58, 120, h * 0.4);
		}, true);
	}
	// -- paper lanterns: the texture wraps once around -----------------------------------------------------------------------
	for (let i = 0; i < 6; i++) {
		const red = i % 3 !== 2;
		const word = pick(['居酒屋', '焼鳥', 'やきとり', '酒', 'ラーメン', 'おでん', '串焼', '祭']);
		want('lantern', 256, 256, (c, w, h) => {
			const grad = c.createLinearGradient(0, 0, 0, h);
			grad.addColorStop(0, red ? '#b51208' : '#d9c7a0');
			grad.addColorStop(0.5, red ? '#ff4a1c' : '#fff3d6');
			grad.addColorStop(1, red ? '#a80f06' : '#cdb98e');
			c.fillStyle = grad;
			c.fillRect(0, 0, w, h);
			c.fillStyle = 'rgba(0,0,0,0.16)';
			for (let y = 6; y < h; y += 13) c.fillRect(0, y, w, 2);         // the bamboo ribs
			c.fillStyle = '#0c0806';
			column(c, word, 6, 24, w / 2 - 12, h - 48, MINCHO);
			column(c, word, w / 2 + 6, 24, w / 2 - 12, h - 48, MINCHO);
		});
	}
	// -- noren (the split curtain in a shop's doorway) and awning cloth ---------------------------------------------------------
	for (let i = 0; i < 6; i++) {
		const [bg, fg] = [['#14254f', '#f2ead8'], ['#7a1712', '#f2ead8'], ['#e9e1cf', '#1a1410'], ['#1d3b2a', '#f2ead8'], ['#2a2a2e', '#e8b04a'], ['#4a1f52', '#f2ead8']][i];
		const word = pick(['ラーメン', '酒', 'そば', 'うどん', '湯', '寿司', 'やきとり', 'おでん']);
		want('noren', 512, 192, (c, w, h) => {
			c.fillStyle = bg;
			c.fillRect(0, 0, w, h);
			c.fillStyle = fg;
			const chars = [...word];
			chars.forEach((ch, k) => line(c, ch, ((k + 0.5) / chars.length) * w, h * 0.52, Math.min(130, (w / chars.length) * 0.8), w / chars.length - 10, MINCHO));
			for (let k = 0; k < 60; k++) { c.fillStyle = `rgba(0,0,0,${random() * 0.12})`; c.fillRect(random() * w, 0, 2, h); }
		});
		want('awning', 512, 128, (c, w, h) => {
			const stripes = i % 2 === 0;
			c.fillStyle = bg;
			c.fillRect(0, 0, w, h);
			if (stripes) { c.fillStyle = fg; for (let x = 0; x < w; x += 64) c.fillRect(x, 0, 32, h); }
			c.fillStyle = stripes ? bg : fg;
			if (stripes) { c.fillRect(60, 24, w - 120, h - 48); c.fillStyle = fg; }
			line(c, shopName(), w / 2, h / 2 + 2, 70, w - 150);
			for (let k = 0; k < 80; k++) { c.fillStyle = `rgba(0,0,0,${random() * 0.14})`; c.fillRect(random() * w, 0, 3, h * random()); }
		});
	}
	// -- a stairwell's enamel plates and paper: the storey's number (0 to 10: 1F to 11F), the rooms' numbers (11 on: 201,
	// 202, 301 ...), and the notices pinned up at the foot of the stairs ---------------------------------------------------
	for (let i = 0; i < 11; i++) want('number', 128, 64, (c, w, h) => {
		c.fillStyle = '#1d3f8a'; c.fillRect(0, 0, w, h);
		c.strokeStyle = '#e8e6dc'; c.lineWidth = 4; c.strokeRect(5, 5, w - 10, h - 10);
		c.fillStyle = '#f0eee4'; line(c, `${i + 1}F`, w / 2, h / 2 + 2, 44, w - 24);
	});
	for (let floor = 2; floor <= 11; floor++) for (let unit = 1; unit <= 2; unit++) want('number', 128, 64, (c, w, h) => {
		c.fillStyle = '#d8d6cc'; c.fillRect(0, 0, w, h);
		c.fillStyle = '#1a1a1a'; line(c, `${floor}0${unit}`, w / 2, h / 2 + 2, 46, w - 16, GOTHIC, 700);
	});
	for (let i = 0; i < 8; i++) want('notice', 160, 224, (c, w, h) => {
		c.fillStyle = i % 3 === 2 ? '#e9dfa0' : '#e6e4dc'; c.fillRect(0, 0, w, h);
		c.fillStyle = i % 4 === 1 ? '#a01818' : '#16130f';
		line(c, ['お知らせ', 'ゴミの出し方', '騒音注意', '火の用心', '自転車置場', '点検のお知らせ', '管理組合', '防犯'][i], w / 2, 30, 26, w - 16);
		c.fillStyle = '#2a2824';
		for (let k = 0; k < 9; k++) line(c, pick(SMALL) + ' ' + pick(SMALL), w / 2, 66 + k * 17, 12, w - 24, GOTHIC, 500);
		c.strokeStyle = '#2a2824'; c.lineWidth = 1.5; c.strokeRect(14, 52, w - 28, h - 66);
	});
	// -- posters and stickers (paper: lit by the street, not from behind) ---------------------------------------------------------
	for (let i = 0; i < 8; i++) {
		want('poster', 256, 352, (c, w, h) => {
			const hue = Math.floor(random() * 360);
			c.fillStyle = `hsl(${hue} ${30 + random() * 40}% ${60 + random() * 25}%)`;
			c.fillRect(0, 0, w, h);
			c.fillStyle = `hsl(${(hue + 150) % 360} 60% 35%)`;
			c.fillRect(0, 0, w, 80);
			c.fillStyle = '#fff';
			line(c, pick(['大売出し', '求人募集', '祭', '迷い猫', '火の用心', 'ライブ', '防犯カメラ作動中', '閉店セール']), w / 2, 42, 44, w - 20);
			c.fillStyle = '#16130f';
			column(c, pick(SHOPS), 20, 96, 90, h - 120, MINCHO);
			for (let k = 0; k < 7; k++) line(c, pick(SMALL) + ' ' + pick(ROMAJI), 178, 110 + k * 32, 18, 130, GOTHIC, 600);
			c.fillStyle = `hsl(${(hue + 40) % 360} 70% 45%)`;
			c.beginPath(); c.arc(180, h - 60, 40, 0, 7); c.fill();
			// Water stains and a torn corner.
			for (let k = 0; k < 14; k++) { c.fillStyle = `rgba(60,50,30,${random() * 0.14})`; c.fillRect(random() * w, random() * h, 30 + random() * 80, 2 + random() * 40); }
		});
	}
	// -- paint on the road ---------------------------------------------------------------------------------------------------------
	for (const word of ['止まれ', '徐行', '30']) {
		want('paint', 256, 512, (c, w, h) => {
			c.clearRect(0, 0, w, h);
			c.fillStyle = '#fff';
			const chars = [...word];
			chars.forEach((ch, k) => {
				c.save();
				c.translate(w / 2, ((k + 0.5) / chars.length) * h);
				c.scale(1, (h / chars.length / w) * 1.05);                  // road lettering is stretched for the driver's eye
				c.font = font(w * 0.86);
				c.textAlign = 'center';
				c.textBaseline = 'middle';
				c.fillText(ch, 0, 0);
				c.restore();
			});
		}, true);
	}

	// -- labels: what is printed on the bottles, cans, boxes and bags on the shops' shelves (they wrap around) --------------------
	const BRANDS = ['ネオ茶', 'コーラ', '緑茶', 'ミルク', '塩', '辛', 'ポテト', 'うまい', 'カレー', '麺', '梅', '鮭', 'ゼロ', 'ソーダ', '珈琲', 'チョコ', '水', 'のり'];
	for (let i = 0; i < 18; i++) {
		const hue = Math.floor(random() * 360), light = i % 4 === 0;
		want('label', 128, 128, (c, w, h) => {
			c.fillStyle = light ? '#f2efe6' : `hsl(${hue} ${55 + random() * 35}% ${30 + random() * 25}%)`;
			c.fillRect(0, 0, w, h);
			c.fillStyle = `hsl(${(hue + 30 + random() * 150) % 360} 80% ${light ? 45 : 60}%)`;
			if (i % 3 === 0) c.fillRect(0, h * 0.62, w, h * 0.2); else if (i % 3 === 1) { c.beginPath(); c.arc(w / 2, h / 2, 46, 0, 7); c.fill(); } else c.fillRect(0, 0, w, 26);
			c.fillStyle = light ? `hsl(${hue} 70% 30%)` : '#fff';
			line(c, BRANDS[i], w / 2, h * 0.46, 46, w - 14, i % 2 ? MINCHO : GOTHIC);
			c.fillStyle = light ? '#222' : 'rgba(255,255,255,0.85)';
			line(c, pick(ROMAJI), w / 2, h - 16, 13, w - 12, GOTHIC, 700);
			line(c, `${100 + Math.floor(random() * 30) * 10}`, w - 24, 14, 14, 40, GOTHIC, 700);
		});
	}

	// -- pack and draw ---------------------------------------------------------------------------------------------------------
	const order = wanted.map((_, i) => i).sort((a, b) => wanted[b].h - wanted[a].h || wanted[b].w - wanted[a].w);
	const PAD = 8;
	let x = PAD, y = PAD, shelf = 0;
	const signs: Sign[] = new Array(wanted.length);
	const placed: [number, number][] = new Array(wanted.length);
	for (const i of order) {
		const s = wanted[i];
		if (x + s.w + PAD > size) { x = PAD; y += shelf + PAD; shelf = 0; }
		if (y + s.h + PAD > tall) throw new Error('neon-rain: the sign atlas is full');
		placed[i] = [x, y];
		shelf = Math.max(shelf, s.h);
		x += s.w + PAD;
	}
	const scratch = document.createElement('canvas');
	wanted.forEach((s, i) => {
		scratch.width = s.w;
		scratch.height = s.h;
		const c = scratch.getContext('2d')!;
		c.clearRect(0, 0, s.w, s.h);
		s.draw(c, s.w, s.h);
		const [px, py] = placed[i];
		if (s.clear) g.clearRect(px - PAD / 2, py - PAD / 2, s.w + PAD, s.h + PAD);
		else {
			// Bleed the edge outwards, so that small mip levels do not pull the atlas's black in.
			g.drawImage(scratch, 0, 0, s.w, s.h, px - PAD / 2, py - PAD / 2, s.w + PAD, s.h + PAD);
		}
		g.drawImage(scratch, px, py);
		signs[i] = { kind: s.kind, rect: [px / size, py / tall, s.w / size, s.h / tall], aspect: s.w / s.h, color: [0, 0, 0] };
	});

	// -- read back: the mean colour of each sign, and the mip levels ---------------------------------------------------------------
	const level0 = new Uint8Array(g.getImageData(0, 0, size, tall).data.buffer);
	const toLinear = (v: number) => Math.pow(v / 255, 2.2);
	wanted.forEach((s, i) => {
		const [px, py] = placed[i];
		let r = 0, gg = 0, b = 0, n = 0;
		for (let yy = py; yy < py + s.h; yy += 5) for (let xx = px; xx < px + s.w; xx += 5) {
			const o = (yy * size + xx) * 4, a = level0[o + 3] / 255;
			r += toLinear(level0[o]) * a; gg += toLinear(level0[o + 1]) * a; b += toLinear(level0[o + 2]) * a; n++;
		}
		signs[i].color = [r / n, gg / n, b / n];
	});
	const levels = [level0];
	let source: HTMLCanvasElement = canvas;
	for (let w = size >> 1, h = tall >> 1; Math.min(w, h) >= 16; w >>= 1, h >>= 1) {
		const smaller = document.createElement('canvas');
		smaller.width = w;
		smaller.height = h;
		const c = smaller.getContext('2d', { willReadFrequently: true })!;
		c.imageSmoothingEnabled = true;
		c.imageSmoothingQuality = 'high';
		c.drawImage(source, 0, 0, w, h);
		levels.push(new Uint8Array(c.getImageData(0, 0, w, h).data.buffer));
		source = smaller;
	}

	const of = {} as Record<SignKind, Sign[]>;
	for (const s of signs) (of[s.kind] ??= []).push(s);
	return { width: size, height: tall, levels, signs, of };
}
