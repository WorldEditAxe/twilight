//! `VK_EXT_memory_decompression`: the GDeflate 1.0 page decoder.
//!
//! A GDeflate page is DEFLATE64 with its bit stream rearranged for a 32-lane SIMD decoder (draft-uralsky-gdeflate): the codes
//! of the blocks are dealt round by round to 32 sub-streams, one per lane, and the 32-bit words of the sub-streams are
//! interleaved in the order the lanes refill from them. The decoder here runs the 32 lanes one after the other on the host
//! and keeps what the lanes share (the input pointer, the order of the refills) exactly as the SIMD one does, so the words
//! are taken from the page in the order the lanes asked for them.

/// The bytes of a page once decompressed, at most (the size of a tile of the stream).
pub const PAGE_BYTES: usize = 65536;

/// The most regions an indirect decompression can take (`maxDecompressionIndirectCount`).
pub const MAX_INDIRECT_COUNT: u64 = 1 << 20;

const LANES: usize = 32;
const MAX_CODE_LEN: usize = 15;

/// Why a page could not be decoded. The bytes written before the failure are kept: the data of a bad page is undefined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// A block header with the reserved type, or a code the tables of the block do not have.
    BadData,
    /// The page ended before its last block.
    Truncated,
    /// The data decompresses to more than the output holds, or a copy reaches before its start.
    Overflow,
}

/// The extra bits and bases of the length symbols 257..=285 (285 is the DEFLATE64 length of 3 to 65538).
const LENGTH_BASE: [u32; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 3];
const LENGTH_EXTRA: [u32; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 16];
/// The bases and extra bits of the distance symbols 0..=31 (30 and 31 are the DEFLATE64 ones).
const DISTANCE_BASE: [u32; 32] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577, 32769, 49153,
];
const DISTANCE_EXTRA: [u32; 32] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14];
/// The order the code lengths of the code length alphabet come in.
const CODE_LENGTH_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/// A canonical Huffman code, decoded the way `puff` does: a code a bit at a time, the first bit of the stream first.
struct Huffman {
    counts: [u16; MAX_CODE_LEN + 1],
    symbols: Vec<u16>,
}

impl Huffman {
    /// The code of the symbols with code lengths `lengths` (0: not in the code). An over-subscribed set of lengths is no code.
    fn new(lengths: &[u8]) -> Result<Huffman, Error> {
        let mut counts = [0u16; MAX_CODE_LEN + 1];
        for &l in lengths {
            counts[l as usize] += 1;
        }
        counts[0] = 0;
        let mut left = 1i32;
        for &c in &counts[1..] {
            left = (left << 1) - i32::from(c);
            if left < 0 {
                return Err(Error::BadData);
            }
        }
        let mut offsets = [0u16; MAX_CODE_LEN + 2];
        for len in 1..=MAX_CODE_LEN {
            offsets[len + 1] = offsets[len] + counts[len];
        }
        let mut symbols = vec![0u16; offsets[MAX_CODE_LEN + 1] as usize];
        for (symbol, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbols[offsets[l as usize] as usize] = symbol as u16;
                offsets[l as usize] += 1;
            }
        }
        Ok(Huffman { counts, symbols })
    }

    /// The symbol the code at the low bits of `bits` is, and the length of the code.
    fn decode(&self, bits: u32) -> Result<(u32, u32), Error> {
        let (mut code, mut first, mut index) = (0i32, 0i32, 0i32);
        for len in 1..=MAX_CODE_LEN {
            code |= ((bits >> (len - 1)) & 1) as i32;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                return Ok((u32::from(self.symbols[(index + (code - first)) as usize]), len as u32));
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(Error::BadData)
    }
}

/// The 32 lanes' bit buffers and the words they refill from.
struct Lanes<'a> {
    page: &'a [u8],
    /// The index of the next word of the page a refill takes.
    next: usize,
    buf: [u64; LANES],
    count: [u32; LANES],
}

impl<'a> Lanes<'a> {
    /// The first round: lane `i` takes word `i`.
    fn new(page: &'a [u8]) -> Lanes<'a> {
        let mut lanes = Lanes { page, next: 0, buf: [0; LANES], count: [0; LANES] };
        for lane in 0..LANES {
            lanes.buf[lane] = u64::from(lanes.word());
            lanes.count[lane] = 32;
        }
        lanes
    }

    /// The next word of the page (zero past its end: a valid page never asks for those, bar the refills after its last code).
    fn word(&mut self) -> u32 {
        let at = self.next * 4;
        self.next += 1;
        match self.page.get(at..at + 4) {
            Some(w) => u32::from_le_bytes(w.try_into().unwrap()),
            None => 0,
        }
    }

    /// The next 32 bits of lane `lane`.
    fn peek(&self, lane: usize) -> u32 {
        self.buf[lane] as u32
    }

    /// One round of consuming: the lanes of `mask` remove `bits[lane]` bits, then those with fewer than 32 left refill, taking
    /// the words in the order of the lanes.
    fn eat(&mut self, mask: u32, bits: &[u32; LANES]) -> Result<(), Error> {
        for lane in (0..LANES).filter(|l| mask >> l & 1 != 0) {
            self.buf[lane] >>= bits[lane];
            self.count[lane] = self.count[lane].saturating_sub(bits[lane]);
        }
        for lane in (0..LANES).filter(|l| mask >> l & 1 != 0) {
            if self.count[lane] < 32 {
                let word = self.word();
                self.buf[lane] |= u64::from(word) << self.count[lane];
                self.count[lane] += 32;
            }
        }
        // A page asks for a few words past its end at the refills after its last code; far more is a page that stopped early.
        if self.next * 4 > self.page.len() + 4 * 2 * LANES {
            return Err(Error::Truncated);
        }
        Ok(())
    }

    /// Lane 0 alone consumes `bits` bits (a block header).
    fn eat_first(&mut self, bits: u32) -> Result<(), Error> {
        let mut all = [0u32; LANES];
        all[0] = bits;
        self.eat(1, &all)
    }
}

/// The output of a page and the position the next byte goes to.
struct Output<'a> {
    bytes: &'a mut [u8],
    at: usize,
}

impl Output<'_> {
    fn push(&mut self, byte: u8) -> Result<(), Error> {
        *self.bytes.get_mut(self.at).ok_or(Error::Overflow)? = byte;
        self.at += 1;
        Ok(())
    }

    /// Reserves `len` bytes and returns where they start.
    fn reserve(&mut self, len: usize) -> Result<usize, Error> {
        let start = self.at;
        if start.checked_add(len).is_none_or(|end| end > self.bytes.len()) {
            return Err(Error::Overflow);
        }
        self.at += len;
        Ok(start)
    }

    /// Fills the `len` bytes from `start` with the bytes `distance` before them (the bytes that repeat when they overlap).
    fn copy(&mut self, start: usize, len: usize, distance: usize) -> Result<(), Error> {
        if distance == 0 || distance > start {
            return Err(Error::Overflow);
        }
        for i in start..start + len {
            self.bytes[i] = self.bytes[i - distance];
        }
        Ok(())
    }
}

/// A length symbol decoded in a round: the copy waits for the distance, which the lane decodes in the next round.
#[derive(Clone, Copy)]
struct Pending {
    start: usize,
    len: usize,
}

/// Decompresses the GDeflate page `page` into `out` (which is zeroed first, like the output of the reference decoder) and
/// returns the bytes the page holds.
pub fn decode_page(page: &[u8], out: &mut [u8]) -> Result<usize, Error> {
    out.fill(0);
    let mut lanes = Lanes::new(page);
    let mut out = Output { bytes: out, at: 0 };
    loop {
        let header = lanes.peek(0);
        let last = header & 1 != 0;
        lanes.eat_first(3)?;
        match header >> 1 & 3 {
            0 => stored_block(&mut lanes, &mut out)?,
            1 => compressed_block(&mut lanes, &mut out, &fixed_code(), &fixed_distance_code())?,
            2 => {
                let (hlit, hdist, hclen) = ((header >> 3 & 31) as usize + 257, (header >> 8 & 31) as usize + 1, (header >> 13 & 15) as usize + 4);
                lanes.eat_first(14)?;
                let (literals, distances) = dynamic_codes(&mut lanes, hlit, hdist, hclen)?;
                compressed_block(&mut lanes, &mut out, &literals, &distances)?;
            }
            _ => return Err(Error::BadData),
        }
        if last {
            return Ok(out.at);
        }
    }
}

/// A block of bytes stored as they are: a 16-bit length, then the bytes, a byte to a lane in each round.
fn stored_block(lanes: &mut Lanes, out: &mut Output) -> Result<(), Error> {
    let size = (lanes.peek(0) & 0xffff) as usize;
    lanes.eat_first(16)?;
    let start = out.reserve(size)?;
    for first in (0..size).step_by(LANES) {
        let round = (size - first).min(LANES);
        let mut bits = [0u32; LANES];
        for lane in 0..round {
            out.bytes[start + first + lane] = lanes.peek(lane) as u8;
            bits[lane] = 8;
        }
        lanes.eat(if round == LANES { u32::MAX } else { (1 << round) - 1 }, &bits)?;
    }
    Ok(())
}

/// The literal/length code of a block with fixed codes.
fn fixed_code() -> Huffman {
    let lengths: Vec<u8> = (0..288).map(|s| if s < 144 { 8 } else if s < 256 { 9 } else if s < 280 { 7 } else { 8 }).collect();
    Huffman::new(&lengths).expect("the fixed code is a code")
}

/// The distance code of a block with fixed codes: all 32 symbols with 5 bits.
fn fixed_distance_code() -> Huffman {
    Huffman::new(&[5; 32]).expect("the fixed distance code is a code")
}

/// Reads the codes of a block with dynamic codes: the code lengths of the code length alphabet (one round, a code length to a
/// lane), then the code lengths of the literal/length and distance symbols (a code to a lane in each round).
fn dynamic_codes(lanes: &mut Lanes, hlit: usize, hdist: usize, hclen: usize) -> Result<(Huffman, Huffman), Error> {
    let mut length_lengths = [0u8; 19];
    let mut bits = [0u32; LANES];
    for lane in 0..hclen {
        length_lengths[CODE_LENGTH_ORDER[lane]] = (lanes.peek(lane) & 7) as u8;
        bits[lane] = 3;
    }
    lanes.eat((1 << hclen) - 1, &bits)?;
    let length_code = Huffman::new(&length_lengths)?;
    let count = hlit + hdist;
    let mut lengths = vec![0u8; count];
    let mut at = 0usize;
    while at < count {
        let mut bits = [0u32; LANES];
        let mut mask = 0u32;
        for lane in 0..LANES {
            if at >= count {
                break;
            }
            let peeked = lanes.peek(lane);
            let (symbol, len) = length_code.decode(peeked)?;
            let (repeat, value, extra) = match symbol {
                0..=15 => (1, symbol as u8, 0),
                16 => {
                    let previous = at.checked_sub(1).map(|p| lengths[p]).ok_or(Error::BadData)?;
                    (3 + (peeked >> len & 3) as usize, previous, 2)
                }
                17 => (3 + (peeked >> len & 7) as usize, 0, 3),
                _ => (11 + (peeked >> len & 127) as usize, 0, 7),
            };
            if at + repeat > count {
                return Err(Error::BadData);
            }
            lengths[at..at + repeat].fill(value);
            at += repeat;
            bits[lane] = len + extra;
            mask |= 1 << lane;
        }
        lanes.eat(mask, &bits)?;
    }
    Ok((Huffman::new(&lengths[..hlit])?, Huffman::new(&lengths[hlit..])?))
}

/// The symbols of a block with the codes `literals` and `distances`, up to its end-of-block symbol. A round decodes a symbol
/// in each lane: a literal, a length (its distance is the symbol of the lane in the next round), a distance of a length the
/// lane decoded in the round before, or the end of the block, after which the lanes decode nothing.
fn compressed_block(lanes: &mut Lanes, out: &mut Output, literals: &Huffman, distances: &Huffman) -> Result<(), Error> {
    let mut pending: [Option<Pending>; LANES] = [None; LANES];
    let mut ended = false;
    loop {
        let mut bits = [0u32; LANES];
        let mut mask = 0u32;
        for lane in 0..LANES {
            let peeked = lanes.peek(lane);
            if let Some(Pending { start, len }) = pending[lane].take() {
                let (symbol, code) = distances.decode(peeked)?;
                let (base, extra) = (DISTANCE_BASE.get(symbol as usize).ok_or(Error::BadData)?, DISTANCE_EXTRA[symbol as usize]);
                let distance = base + (peeked >> code & ((1u32 << extra) - 1));
                out.copy(start, len, distance as usize)?;
                bits[lane] = code + extra;
                mask |= 1 << lane;
                continue;
            }
            if ended {
                continue;
            }
            let (symbol, code) = literals.decode(peeked)?;
            mask |= 1 << lane;
            match symbol {
                0..=255 => {
                    out.push(symbol as u8)?;
                    bits[lane] = code;
                }
                256 => {
                    ended = true;
                    bits[lane] = code;
                }
                257..=285 => {
                    let i = symbol as usize - 257;
                    let len = LENGTH_BASE[i] + (peeked >> code & ((1u64 << LENGTH_EXTRA[i]) - 1) as u32);
                    let start = out.reserve(len as usize)?;
                    pending[lane] = Some(Pending { start, len: len as usize });
                    bits[lane] = code + LENGTH_EXTRA[i];
                }
                _ => return Err(Error::BadData),
            }
        }
        lanes.eat(mask, &bits)?;
        // The round of the end of the block also decoded the lengths of the lanes before it: their distances are the last round.
        if ended && pending.iter().all(Option::is_none) {
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The test vectors: pages made by the reference compressor (NVIDIA's libdeflate with GDeflate, levels 0, 1, 6 and 12).
    /// `u32` count, then per case `{ kind: u8, level: u8, 0: u16, size: u32, seed: u32, compressed: u32, bytes padded to 4 }`.
    const VECTORS: &[u8] = include_bytes!("decompress_vectors.bin");

    fn xorshift(x: &mut u32) -> u32 {
        *x ^= *x << 13;
        *x ^= *x >> 17;
        *x ^= *x << 5;
        *x
    }

    const VOCABULARY: [&str; 16] = [
        "the ", "quick ", "brown ", "fox ", "jumps ", "over ", "lazy ", "dog ", "and ", "runs ", "away ", "from ", "everything\n", "GDeflate ", "page ", "stream ",
    ];

    /// The input the generator of the vectors made for `kind`.
    fn chunk(kind: u8, size: usize, rng: &mut u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(size);
        match kind {
            0 => {
                while out.len() < size {
                    out.extend_from_slice(VOCABULARY[(xorshift(rng) % 16) as usize].as_bytes());
                }
            }
            1 => out.extend((0..size).map(|_| (xorshift(rng) >> 24) as u8)),
            2 => out.resize(size, 0),
            3 => {
                while out.len() < size {
                    let value = (xorshift(rng) >> 24) as u8;
                    let run = xorshift(rng) % 300 + 1;
                    out.extend((0..run).map(|_| value));
                }
            }
            _ => {
                out.extend((0..size).map(|_| {
                    let r = xorshift(rng);
                    if r & 3 == 0 { (r >> 24) as u8 } else { b'a' + ((r >> 8) % 5) as u8 }
                }));
            }
        }
        out.truncate(size);
        out
    }

    fn plaintext(kind: u8, size: usize, seed: u32) -> Vec<u8> {
        let mut rng = seed;
        if kind != 4 {
            return chunk(if kind == 5 { 4 } else { kind }, size, &mut rng);
        }
        let mut out = Vec::with_capacity(size);
        while out.len() < size {
            let n = (size - out.len()).min(4096);
            let k = (xorshift(&mut rng) % 4) as u8;
            out.extend(chunk(if k == 3 { 4 } else { k }, n, &mut rng));
        }
        out
    }

    fn word(at: &mut usize) -> u32 {
        let w = u32::from_le_bytes(VECTORS[*at..*at + 4].try_into().unwrap());
        *at += 4;
        w
    }

    #[test]
    fn the_pages_of_the_reference_compressor_decode_to_their_input() {
        let mut at = 0;
        let count = word(&mut at);
        assert!(count > 100);
        for _ in 0..count {
            let kind = VECTORS[at];
            let level = VECTORS[at + 1];
            at += 4;
            let (size, seed, compressed) = (word(&mut at) as usize, word(&mut at), word(&mut at) as usize);
            let page = &VECTORS[at..at + compressed];
            at += compressed.next_multiple_of(4);
            let expected = plaintext(kind, size, seed);
            let mut out = vec![0xaa; size];
            let result = decode_page(page, &mut out);
            assert_eq!(result, Ok(size), "kind {kind} level {level} size {size}");
            assert!(out == expected, "kind {kind} level {level} size {size}");
        }
        assert_eq!(at, VECTORS.len());
    }

    #[test]
    fn a_page_decodes_into_an_output_larger_than_its_data_with_zeros_after() {
        let mut at = 0;
        let _ = word(&mut at);
        let kind = VECTORS[at];
        at += 4;
        let (size, seed, compressed) = (word(&mut at) as usize, word(&mut at), word(&mut at) as usize);
        let page = &VECTORS[at..at + compressed];
        let mut out = vec![0xaa; size + 16];
        assert_eq!(decode_page(page, &mut out), Ok(size));
        assert_eq!(&out[..size], &plaintext(kind, size, seed)[..]);
        assert!(out[size..].iter().all(|&b| b == 0));
    }

    #[test]
    fn a_page_that_is_larger_than_the_output_is_an_overflow() {
        let mut at = 0;
        let _ = word(&mut at);
        // The first case with a size of 1000 bytes.
        loop {
            let size = u32::from_le_bytes(VECTORS[at + 4..at + 8].try_into().unwrap()) as usize;
            let compressed = u32::from_le_bytes(VECTORS[at + 12..at + 16].try_into().unwrap()) as usize;
            if size == 1000 {
                let page = &VECTORS[at + 16..at + 16 + compressed];
                let mut out = vec![0; 999];
                assert_eq!(decode_page(page, &mut out), Err(Error::Overflow));
                return;
            }
            at += 16 + compressed.next_multiple_of(4);
        }
    }

    #[test]
    fn a_page_of_zeros_is_a_truncated_stream() {
        let mut out = vec![0; 100];
        assert!(decode_page(&[0u8; 128], &mut out).is_err());
        assert!(decode_page(&[], &mut out).is_err());
    }

    #[test]
    fn huffman_codes_that_are_over_subscribed_are_refused() {
        assert!(Huffman::new(&[1, 1, 1]).is_err());
        assert!(Huffman::new(&[1, 1]).is_ok());
        assert!(Huffman::new(&[0, 0]).is_ok());
    }
}
