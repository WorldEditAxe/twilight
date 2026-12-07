// The lettering of Hōrai's interiors: every sign, price tag, label, spine and notice reads as words because it is
// words. They are drawn once with the browser's own fonts into one sheet (2048 by 4096, one byte a texel) and the
// materials look their strings up in it by number: words() in shaders/common.glsl. Small print is words too: the
// lines of a notice, of a newspaper's column or of the back of a label are whole sentences from the sheet, set one
// after another (smallPrint() there).
//
// The sheet is a grid of cells, four across and sixty-four down, each 512 by 64 texels; string n is in column n % 4
// of row n / 4. A cell holds one line, centred, drawn so that `em` ems of type span the cell: a group of strings
// shares its `em`, so that a material which maps a cell onto a box `em` : 1.28 in shape gets its letters undistorted.
// A string too long for its cell is narrowed to fit. The names of shops, brands and people are made up.

export const LETTER_SHEET = 2048, LETTER_SHEET_HEIGHT = 4096;
const COLS = 4, ROWS = 64, CW = LETTER_SHEET / COLS, CH = LETTER_SHEET_HEIGHT / ROWS;

interface Group { em: number; mono?: boolean; left?: boolean; strings: string[] }

/** The strings, in the order of their numbers (the comments give each group's first number; the shaders use them). */
const GROUPS: Group[] = [
	/*   0 */ { em: 8, strings: ['つめたいお飲み物', 'COLD DRINKS', 'ソフトドリンク', 'お茶・コーヒー'] },
	/*   4 */ { em: 8, strings: ['おにぎり・弁当', 'サンドイッチ', 'FRESH DELI', '毎日入荷'] },
	/*   8 */ { em: 5, strings: ['お菓子', 'パン', '日用品', 'カップ麺'] },
	/*  12 */ { em: 7, strings: ['SNACKS', 'BREAD', 'DAILY GOODS', 'NOODLES'] },
	/*  16 */ { em: 2.6, strings: ['¥128', '¥98', '¥158', '¥213', '¥108', '¥298', '¥178', '¥88'] },
	/*  24 */ { em: 6.5, strings: ['(税込 ¥138)', '(税込 ¥105)', '(税込 ¥170)', '(税込 ¥230)', '(税込 ¥116)', '(税込 ¥321)', '(税込 ¥192)', '(税込 ¥95)'] },
	/*  32 */ { em: 6, strings: ['新発売', '期間限定', 'おすすめ', '本日のお買得'] },
	/*  36 */ { em: 9, strings: ['フルーツグミ  NEW', '濃厚みそラーメン', 'あったか かけうどん', '朝のコーヒー ¥100'] },
	/*  40 */ { em: 4.5, strings: ['¥138', '2個で¥200', 'NEW', '半額'] },
	/*  44 */ { em: 7, strings: ['週刊ホウライ', 'HORAI LIFE', '月刊 星と島', 'くらしと庭'] },
	/*  48 */ { em: 6, strings: ['ペットボトル', 'カン・ビン', 'もえるゴミ'] },
	/*  51 */ { em: 2.2, strings: ['ATM'] },
	/*  52 */ { em: 8, strings: ['コロッケ', 'からあげ', '肉まん', 'フランクフルト', 'アメリカンドッグ', 'ホウライマート', 'HORAI MART', '24時間営業'] },
	/*  60 */ { em: 5, strings: ['ほうらい', 'そらみず', 'SORA', 'ひより', 'しまの恵み', 'KUMO', 'もちもち', 'うみかぜ',
		'ほしぞら', 'やまびこ', 'ツキミ堂', 'HOSHI', 'かおり', 'あさつゆ', 'ポテまる', 'まめ太郎'] },
	/*  76 */ { em: 6, strings: ['緑茶 500ml', '天然水', 'うすしお味', 'しょうゆ味', 'ツナマヨ', '幕の内弁当', 'たまごサンド', 'ミルクチョコ'] },
	/*  84 */ { em: 9, strings: ['星の島の歩き方', '庭木の手入れ', '日本の山野草', 'SOLAR SYSTEM', '木工入門', '味噌と暮らす', 'A HISTORY OF TEA', '海辺の料理',
		'囲碁の定石', 'ピアノ小品集', 'TYPE & FORM', '雲の図鑑', '夜の灯台', '川釣り読本', 'THE QUIET ISLAND', '染めと織り'] },
	/* 100 */ { em: 10, strings: ['お知らせ', 'ごみ収集日のご案内', '自治会だより', '夏祭り 8月16日', '設備点検のお知らせ', '落とし物があります'] },
	/* 106 */ { em: 5, strings: ['101 田中', '102 山本', '201 佐藤', '203 鈴木', '204 小林', '301 高橋', '302 渡辺', '管理人室'] },
	/* 114 */ { em: 20, mono: true, left: true, strings: ["const island = await load('horai');", 'for (const lamp of lamps) {', '  scene.add(lamp.at(x, y, z));', '}',
		'export function render(t: number) {', '  const sun = orbit(t * 0.01);', '  return draw(scene, sun);', '// TODO: fireflies at dusk'] },
	/* 122 */ { em: 1.4, strings: ['12', '3', '6', '9'] },
	/* 126 */ { em: 10, strings: ['いらっしゃいませ', 'コピー・プリント'] },
	// Small print: whole lines, set small (a notice's body, a column of news, a page of a book).
	/* 128 */ { em: 22, left: true, strings: [
		'毎週火曜日と金曜日は燃えるごみの収集日です。朝八時までに', '集積所へお出しください。資源ごみは第二・第四水曜日です。',
		'島の夏祭りは八月十六日の夕方から、公園の広場で行います。', '屋台と盆踊り、子ども向けのくじ引きもあります。ぜひどうぞ。',
		'給水設備の点検のため、来週月曜の午後一時から三時まで断水', 'となります。ご不便をおかけしますが、ご協力をお願いします。',
		'廊下や階段に私物を置かないでください。避難の妨げになります。', '自転車は必ず所定の駐輪場に停め、鍵をかけてください。',
		'ロビーで傘の忘れ物がありました。管理人室で預かっています。', '夜十時以降の楽器の演奏や洗濯機のご使用はお控えください。',
		'渡り橋の灯りは日没から夜明けまで点灯します。足もとに注意。', '星の観察会を来月の新月の晩に開きます。望遠鏡は三台あります。',
		'庭の桜は今年も見ごろを迎えました。枝を折らないでください。', '湖のほとりで鯉にえさをやるときは、決められた量を守ること。',
		'The footbridge lamps are lit from dusk until dawn.', 'Please keep the gallery and the stairs clear at all times.',
		'Rice from the island paddies is milled every Thursday.', 'Lost umbrellas are kept in the caretaker\'s room for a month.',
		'水車小屋では毎週木曜に粉をひきます。見学は自由です。', '図書コーナーの本は二週間まで借りられます。返却は箱へ。',
		'今月の当番は二〇三号室と三〇一号室です。よろしくお願いします。', '台風の接近が予想されるときは、ベランダの物を室内へ。',
		'コンビニの営業時間は二十四時間です。宅配便も受け付けます。', '次回の自治会の集まりは第一土曜の午前十時、集会室にて。'] },
	// What is printed on the back of a pack.
	/* 152 */ { em: 13, left: true, strings: ['原材料名:緑茶(国産)、ビタミンC', '内容量 500ml  要冷蔵 10℃以下', '賞味期限 キャップ上部に記載', '栄養成分表示 100mlあたり',
		'エネルギー 18kcal たんぱく質 0g', '脂質 0g 炭水化物 4.5g 食塩 0.02g', '保存方法:直射日光を避けて保存', 'お客様相談室 0120-00-1234'] },
	// More of what the shelves need, so that a full shelf does not repeat itself: brands, goods, prices, titles.
	/* 160 */ { em: 5, strings: ['こもれび', 'ASAHINA', 'みなと屋', 'しずく', 'NAGI', 'はなまる', 'ゆきどけ', 'とんぼ印',
		'KAZE', 'ふくろう', 'あおぞら', 'こだま', 'MIDORI', 'つばめ', 'なごみ', 'ほたる'] },
	/* 176 */ { em: 6, strings: ['ほうじ茶 525ml', '麦茶 600ml', 'カフェオレ', 'りんごジュース', 'のり塩味', 'コンソメ味', '梅おにぎり', '鮭弁当',
		'ハムサンド', '抹茶ラテ', 'レモン水', 'ミルクティー', 'えびせん', '黒糖かりんとう', 'やきそばパン', 'バター クッキー'] },
	/* 192 */ { em: 2.6, strings: ['¥148', '¥118', '¥168', '¥238', '¥198', '¥328', '¥78', '¥258'] },
	/* 200 */ { em: 6.5, strings: ['(税込 ¥159)', '(税込 ¥127)', '(税込 ¥181)', '(税込 ¥257)', '(税込 ¥213)', '(税込 ¥354)', '(税込 ¥84)', '(税込 ¥278)'] },
	/* 208 */ { em: 9, strings: ['島の気象ノート', '写真で見る星座', 'やさしい和菓子', 'ORBITS AND TIDES', '竹細工の基本', '発酵のある食卓', 'A YEAR OF MOSS', '湖の魚たち',
		'詰碁百題', 'ギター教本', 'GRIDS & MARGINS', '風の名前', '灯りの歴史', '里山の昆虫', 'NOTES ON RAIN', '藍染めの手帖',
		'月の満ち欠け', '小さな庭の設計', '日本の民家', 'THE PAPER LANTERN', '土と器', 'だしの教科書', 'A FIELD GUIDE TO FERNS', '水辺の鳥',
		'将棋の手筋', '弦楽四重奏曲集', 'LETTERFORMS', '霧の図鑑', '橋をかける', '山の天気', 'ISLANDS IN THE SKY', '絣と縞'] }
];

const SANS = '"Noto Sans JP", "Noto Sans CJK JP", "Hiragino Kaku Gothic ProN", "Yu Gothic", Meiryo, "IPAPGothic", "IPAGothic", sans-serif';
const MONO = '"DejaVu Sans Mono", Menlo, Consolas, monospace';

/** Draws the sheet: LETTER_SHEET by LETTER_SHEET_HEIGHT bytes, the ink's coverage, the first row the top of the first cells. */
export function makeLettering(): Uint8Array {
	const canvas = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(LETTER_SHEET, LETTER_SHEET_HEIGHT) : Object.assign(document.createElement('canvas'), { width: LETTER_SHEET, height: LETTER_SHEET_HEIGHT });
	const g = canvas.getContext('2d', { willReadFrequently: true }) as OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D;
	g.fillStyle = '#000';
	g.fillRect(0, 0, LETTER_SHEET, LETTER_SHEET_HEIGHT);
	g.fillStyle = '#fff';
	g.textBaseline = 'middle';
	const size = CH / 1.28, pad = 6;
	let n = 0;
	for (const group of GROUPS) {
		g.font = `${group.mono ? '' : 'bold '}${size}px ${group.mono ? MONO : SANS}`;
		g.textAlign = group.left ? 'left' : 'center';
		const sx = (CW - 2 * pad) / (group.em * size);       // `em` ems of type across the cell (less a margin, against bleeding)
		for (const text of group.strings) {
			if (n >= COLS * ROWS) throw new Error('lettering: the sheet is full');
			const x = (n % COLS) * CW, y = Math.floor(n / COLS) * CH;
			g.save();
			g.beginPath(); g.rect(x, y, CW, CH); g.clip();
			g.translate(x + (group.left ? pad : CW / 2), y + CH / 2 + 1);
			g.scale(sx, (CH - 8) / CH);
			g.fillText(text, 0, 0, group.em * size);
			g.restore();
			n++;
		}
	}
	const rgba = g.getImageData(0, 0, LETTER_SHEET, LETTER_SHEET_HEIGHT).data, out = new Uint8Array(LETTER_SHEET * LETTER_SHEET_HEIGHT);
	for (let i = 0; i < out.length; i++) out[i] = rgba[i * 4];
	return out;
}
