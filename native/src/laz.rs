//! LAZ block decompression: POINT10 v2, optionally interleaved with GPSTIME11 v2.
//!
//! Twin of `vispyx/lidar/_laz_coder.py` and `_laz_items.py`, which explain the
//! format and are the reference: the records and the number of bytes consumed
//! have to match exactly, also on corrupt input. Nothing is validated here.
//! Reading past the end yields zeros and moves the position beyond the data,
//! which is how the Python side notices that a block is incomplete.

const MIN_LENGTH: u32 = 1 << 24;

const BIT_SHIFT: u32 = 13;
const BIT_MAX_COUNT: u32 = 1 << BIT_SHIFT;
const SYMBOL_SHIFT: u32 = 15;
const SYMBOL_MAX_COUNT: u32 = 1 << SYMBOL_SHIFT;

const POINT10_SIZE: usize = 20;
const GPSTIME_SIZE: usize = 8;

struct BitModel {
    zeros: u32,
    total: u32,
    zero_probability: u32,
    cycle: u32,
    until_update: u32,
}

impl BitModel {
    fn new() -> Self {
        BitModel {
            zeros: 1,
            total: 2,
            zero_probability: 1 << (BIT_SHIFT - 1),
            cycle: 4,
            until_update: 4,
        }
    }

    fn update(&mut self) {
        self.total += self.cycle;
        if self.total > BIT_MAX_COUNT {
            self.total = (self.total + 1) >> 1;
            self.zeros = (self.zeros + 1) >> 1;
            if self.zeros == self.total {
                self.total += 1;
            }
        }
        let scale = 0x8000_0000 / self.total;
        self.zero_probability = (self.zeros * scale) >> (31 - BIT_SHIFT);
        self.cycle = ((5 * self.cycle) >> 2).min(64);
        self.until_update = self.cycle;
    }
}

struct SymbolModel {
    counts: Vec<u32>,
    starts: Vec<u32>,
    total: u32,
    cycle: u32,
    until_update: u32,
}

impl SymbolModel {
    fn new(size: usize) -> Self {
        let mut model = SymbolModel {
            counts: vec![1; size],
            starts: vec![0; size],
            total: 0,
            cycle: size as u32,
            until_update: 0,
        };
        model.update();
        model.cycle = (size as u32 + 6) >> 1;
        model.until_update = model.cycle;
        model
    }

    fn update(&mut self) {
        self.total += self.cycle;
        if self.total > SYMBOL_MAX_COUNT {
            self.total = 0;
            for count in &mut self.counts {
                *count = (*count + 1) >> 1;
                self.total += *count;
            }
        }
        let scale = 0x8000_0000 / self.total;
        let mut before = 0;
        for (start, count) in self.starts.iter_mut().zip(&self.counts) {
            *start = (scale * before) >> (31 - SYMBOL_SHIFT);
            before += count;
        }
        let max_cycle = (self.counts.len() as u32 + 6) << 3;
        self.cycle = ((5 * self.cycle) >> 2).min(max_cycle);
        self.until_update = self.cycle;
    }
}

struct Decoder<'a> {
    data: &'a [u8],
    position: usize,
    value: u32,
    length: u32,
}

impl<'a> Decoder<'a> {
    fn new(data: &'a [u8], position: usize) -> Self {
        let mut decoder = Decoder {
            data,
            position,
            value: 0,
            length: u32::MAX,
        };
        for _ in 0..4 {
            decoder.value = (decoder.value << 8) | decoder.byte();
        }
        decoder
    }

    #[inline]
    fn byte(&mut self) -> u32 {
        let byte = self.data.get(self.position).copied().unwrap_or(0);
        self.position += 1;
        u32::from(byte)
    }

    #[inline]
    fn exhausted(&self) -> bool {
        self.position > self.data.len()
    }

    #[inline]
    fn renormalize(&mut self) {
        while self.length < MIN_LENGTH {
            self.value = (self.value << 8) | self.byte();
            self.length <<= 8;
        }
    }

    #[inline]
    fn bit(&mut self, model: &mut BitModel) -> i64 {
        let split = model.zero_probability * (self.length >> BIT_SHIFT);
        let one = self.value >= split;
        if one {
            self.value -= split;
            self.length -= split;
        } else {
            self.length = split;
            model.zeros += 1;
        }
        self.renormalize();
        model.until_update -= 1;
        if model.until_update == 0 {
            model.update();
        }
        i64::from(one)
    }

    #[inline]
    fn symbol(&mut self, model: &mut SymbolModel) -> usize {
        let unit = self.length >> SYMBOL_SHIFT;
        let target = self.value / unit;
        // El ultimo simbolo cuya tajada empieza en `target` o antes.
        let (mut low, mut high) = (0, model.starts.len());
        while high - low > 1 {
            let middle = (low + high) / 2;
            if model.starts[middle] <= target {
                low = middle;
            } else {
                high = middle;
            }
        }
        let start = model.starts[low] * unit;
        let end = match model.starts.get(low + 1) {
            Some(next) => next * unit,
            None => self.length,
        };
        self.value -= start;
        self.length = end - start;
        self.renormalize();
        model.counts[low] += 1;
        model.until_update -= 1;
        if model.until_update == 0 {
            model.update();
        }
        low
    }

    #[inline]
    fn raw_bits(&mut self, count: u32) -> i64 {
        if count > 19 {
            let low = self.raw_bits(16);
            return (self.raw_bits(count - 16) << 16) | low;
        }
        self.length >>= count;
        let result = self.value / self.length;
        self.value -= self.length * result;
        self.renormalize();
        i64::from(result)
    }

    fn raw_int32(&mut self) -> i64 {
        let low = self.raw_bits(16);
        (self.raw_bits(16) << 16) | low
    }
}

/// Integers stored as a correction to a prediction.
struct IntegerDecoder {
    bits: usize,
    k: usize,
    k_models: Vec<Option<SymbolModel>>,
    zero_model: BitModel,
    models: Vec<Option<SymbolModel>>,
}

const MODELED_BITS: usize = 8;

impl IntegerDecoder {
    fn new(bits: usize, contexts: usize) -> Self {
        IntegerDecoder {
            bits,
            k: 0,
            k_models: (0..contexts).map(|_| None).collect(),
            zero_model: BitModel::new(),
            models: (0..=bits).map(|_| None).collect(),
        }
    }

    #[inline]
    fn decode32(&mut self, decoder: &mut Decoder, prediction: i32, context: usize) -> i32 {
        (i64::from(prediction) + self.correction(decoder, context)) as i32
    }

    #[inline]
    fn decode16(&mut self, decoder: &mut Decoder, prediction: u16, context: usize) -> u16 {
        (i64::from(prediction) + self.correction(decoder, context)) as u16
    }

    #[inline]
    fn correction(&mut self, decoder: &mut Decoder, context: usize) -> i64 {
        let symbols = self.bits + 1;
        let model = self.k_models[context].get_or_insert_with(|| SymbolModel::new(symbols));
        let k = decoder.symbol(model);
        self.k = k;
        if k == 0 {
            return decoder.bit(&mut self.zero_model);
        }
        if k == 32 {
            return i64::from(i32::MIN);
        }
        let model =
            self.models[k].get_or_insert_with(|| SymbolModel::new(1 << k.min(MODELED_BITS)));
        let mut value = decoder.symbol(model) as i64;
        if k > MODELED_BITS {
            let low_bits = k - MODELED_BITS;
            value = (value << low_bits) | decoder.raw_bits(low_bits as u32);
        }
        if value >= 1 << (k - 1) {
            value + 1
        } else {
            value - ((1 << k) - 1)
        }
    }
}

#[derive(Clone, Copy)]
struct RunningMedian {
    values: [i32; 5],
    drop_highest: bool,
}

impl RunningMedian {
    fn new() -> Self {
        RunningMedian {
            values: [0; 5],
            drop_highest: true,
        }
    }

    #[inline]
    fn median(&self) -> i32 {
        self.values[2]
    }

    #[inline]
    fn add(&mut self, value: i32) {
        let values = &mut self.values;
        let middle = values[2];
        if self.drop_highest {
            self.drop_highest = value < middle;
            // Hueco arriba: se recorren hacia el los que son mayores.
            let mut index = 4;
            while index > 0 && values[index - 1] > value {
                values[index] = values[index - 1];
                index -= 1;
            }
            values[index] = value;
        } else {
            self.drop_highest = middle >= value;
            let mut index = 0;
            while index < 4 && values[index + 1] <= value {
                values[index] = values[index + 1];
                index += 1;
            }
            values[index] = value;
        }
    }
}

const RETURN_GROUP: [[u8; 8]; 8] = [
    [15, 14, 13, 12, 11, 10, 9, 8],
    [14, 0, 1, 3, 6, 10, 10, 9],
    [13, 1, 2, 4, 7, 11, 11, 10],
    [12, 3, 4, 5, 8, 12, 12, 11],
    [11, 6, 7, 8, 9, 13, 13, 12],
    [10, 10, 11, 12, 13, 14, 14, 13],
    [9, 10, 11, 12, 13, 14, 15, 14],
    [8, 9, 10, 11, 12, 13, 14, 15],
];

const CHANGED_SOURCE: usize = 1;
const CHANGED_USER: usize = 2;
const CHANGED_ANGLE: usize = 4;
const CHANGED_CLASS: usize = 8;
const CHANGED_INTENSITY: usize = 16;
const CHANGED_RETURN: usize = 32;

type ByteModels = Vec<Option<SymbolModel>>;

fn byte_models() -> ByteModels {
    (0..256).map(|_| None).collect()
}

/// A byte whose model depends on the previous value.
#[inline]
fn next_byte(decoder: &mut Decoder, models: &mut ByteModels, previous: u8) -> u8 {
    let model = models[previous as usize].get_or_insert_with(|| SymbolModel::new(256));
    decoder.symbol(model) as u8
}

struct Point10 {
    x: i32,
    y: i32,
    z: i32,
    return_byte: u8,
    classification: u8,
    angle: u8,
    user_data: u8,
    source: u16,
    changed_model: SymbolModel,
    return_models: ByteModels,
    class_models: ByteModels,
    user_models: ByteModels,
    angle_models: [SymbolModel; 2],
    intensity_decoder: IntegerDecoder,
    source_decoder: IntegerDecoder,
    dx_decoder: IntegerDecoder,
    dy_decoder: IntegerDecoder,
    z_decoder: IntegerDecoder,
    intensities: [u16; 16],
    dx_medians: [RunningMedian; 16],
    dy_medians: [RunningMedian; 16],
    heights: [i32; 8],
}

impl Point10 {
    fn new(first: &[u8]) -> Self {
        let int32 = |at: usize| i32::from_le_bytes(first[at..at + 4].try_into().unwrap());
        Point10 {
            x: int32(0),
            y: int32(4),
            z: int32(8),
            return_byte: first[14],
            classification: first[15],
            angle: first[16],
            user_data: first[17],
            source: u16::from_le_bytes([first[18], first[19]]),
            changed_model: SymbolModel::new(64),
            return_models: byte_models(),
            class_models: byte_models(),
            user_models: byte_models(),
            angle_models: [SymbolModel::new(256), SymbolModel::new(256)],
            intensity_decoder: IntegerDecoder::new(16, 4),
            source_decoder: IntegerDecoder::new(16, 1),
            dx_decoder: IntegerDecoder::new(32, 2),
            dy_decoder: IntegerDecoder::new(32, 22),
            z_decoder: IntegerDecoder::new(32, 20),
            intensities: [0; 16],
            dx_medians: [RunningMedian::new(); 16],
            dy_medians: [RunningMedian::new(); 16],
            heights: [0; 8],
        }
    }

    #[inline]
    fn next(&mut self, decoder: &mut Decoder, record: &mut [u8]) {
        let changed = decoder.symbol(&mut self.changed_model);
        if changed & CHANGED_RETURN != 0 {
            self.return_byte = next_byte(decoder, &mut self.return_models, self.return_byte);
        }
        let number = (self.return_byte & 7) as usize;
        let returns = ((self.return_byte >> 3) & 7) as usize;
        let group = RETURN_GROUP[returns][number] as usize;
        let level = returns.abs_diff(number);

        if changed & CHANGED_INTENSITY != 0 {
            self.intensities[group] =
                self.intensity_decoder
                    .decode16(decoder, self.intensities[group], group.min(3));
        }
        if changed & CHANGED_CLASS != 0 {
            self.classification = next_byte(decoder, &mut self.class_models, self.classification);
        }
        if changed & CHANGED_ANGLE != 0 {
            let direction = ((self.return_byte >> 6) & 1) as usize;
            let step = decoder.symbol(&mut self.angle_models[direction]) as u8;
            self.angle = self.angle.wrapping_add(step);
        }
        if changed & CHANGED_USER != 0 {
            self.user_data = next_byte(decoder, &mut self.user_models, self.user_data);
        }
        if changed & CHANGED_SOURCE != 0 {
            self.source = self.source_decoder.decode16(decoder, self.source, 0);
        }

        let single = usize::from(returns == 1);
        let median = &mut self.dx_medians[group];
        let step = self.dx_decoder.decode32(decoder, median.median(), single);
        self.x = self.x.wrapping_add(step);
        median.add(step);

        let median = &mut self.dy_medians[group];
        let context = single + (self.dx_decoder.k & !1).min(20);
        let step = self.dy_decoder.decode32(decoder, median.median(), context);
        self.y = self.y.wrapping_add(step);
        median.add(step);

        let k = (self.dx_decoder.k + self.dy_decoder.k) / 2;
        let context = single + (k & !1).min(18);
        self.z = self
            .z_decoder
            .decode32(decoder, self.heights[level], context);
        self.heights[level] = self.z;

        record[0..4].copy_from_slice(&self.x.to_le_bytes());
        record[4..8].copy_from_slice(&self.y.to_le_bytes());
        record[8..12].copy_from_slice(&self.z.to_le_bytes());
        record[12..14].copy_from_slice(&self.intensities[group].to_le_bytes());
        record[14] = self.return_byte;
        record[15] = self.classification;
        record[16] = self.angle;
        record[17] = self.user_data;
        record[18..20].copy_from_slice(&self.source.to_le_bytes());
    }
}

const MULTIPLE: usize = 500;
const MINUS: i32 = -10;
const UNCHANGED: usize = 511;
const FULL: usize = 512;
const CODES: usize = 516;

struct GpsTime {
    multiple_model: SymbolModel,
    no_step_model: SymbolModel,
    step_decoder: IntegerDecoder,
    current: usize,
    newest: usize,
    times: [i64; 4],
    steps: [i32; 4],
    outliers: [u32; 4],
}

impl GpsTime {
    fn new(first: &[u8]) -> Self {
        GpsTime {
            multiple_model: SymbolModel::new(CODES),
            no_step_model: SymbolModel::new(6),
            step_decoder: IntegerDecoder::new(32, 9),
            current: 0,
            newest: 0,
            times: [i64::from_le_bytes(first.try_into().unwrap()), 0, 0, 0],
            steps: [0; 4],
            outliers: [0; 4],
        }
    }

    #[inline]
    fn next(&mut self, decoder: &mut Decoder) -> i64 {
        while !decoder.exhausted() {
            if self.steps[self.current] == 0 {
                let code = decoder.symbol(&mut self.no_step_model);
                if code <= 2 {
                    self.without_step(decoder, code);
                    break;
                }
                self.current = (self.current + code - 2) & 3;
            } else {
                let code = decoder.symbol(&mut self.multiple_model);
                if code <= FULL {
                    self.with_step(decoder, code);
                    break;
                }
                self.current = (self.current + code - FULL) & 3;
            }
        }
        self.times[self.current]
    }

    fn without_step(&mut self, decoder: &mut Decoder, code: usize) {
        if code == 1 {
            let step = self.step_decoder.decode32(decoder, 0, 0);
            self.set_step(step);
            self.advance(step);
        } else if code == 2 {
            self.full_time(decoder);
        }
    }

    #[inline]
    fn with_step(&mut self, decoder: &mut Decoder, code: usize) {
        let previous = self.steps[self.current];
        let steps = &mut self.step_decoder;
        if code == UNCHANGED {
            return;
        }
        if code == FULL {
            self.full_time(decoder);
        } else if code == 1 {
            let step = steps.decode32(decoder, previous, 1);
            self.advance(step);
            self.outliers[self.current] = 0;
        } else if code == 0 {
            let step = steps.decode32(decoder, 0, 7);
            self.outlier(step);
        } else if code < MULTIPLE {
            let context = if code < 10 { 2 } else { 3 };
            let step = steps.decode32(decoder, previous.wrapping_mul(code as i32), context);
            self.advance(step);
        } else if code == MULTIPLE {
            let step = steps.decode32(decoder, previous.wrapping_mul(code as i32), 4);
            self.outlier(step);
        } else {
            let multiple = MULTIPLE as i32 - code as i32;
            let prediction = previous.wrapping_mul(multiple);
            if multiple > MINUS {
                let step = steps.decode32(decoder, prediction, 5);
                self.advance(step);
            } else {
                let step = steps.decode32(decoder, prediction, 6);
                self.outlier(step);
            }
        }
    }

    fn set_step(&mut self, step: i32) {
        self.steps[self.current] = step;
        self.outliers[self.current] = 0;
    }

    fn outlier(&mut self, step: i32) {
        self.outliers[self.current] += 1;
        if self.outliers[self.current] > 3 {
            self.set_step(step);
        }
        self.advance(step);
    }

    #[inline]
    fn advance(&mut self, step: i32) {
        self.times[self.current] = self.times[self.current].wrapping_add(i64::from(step));
    }

    fn full_time(&mut self, decoder: &mut Decoder) {
        let prediction = (self.times[self.current] >> 32) as i32;
        let high = self.step_decoder.decode32(decoder, prediction, 8);
        self.newest = (self.newest + 1) & 3;
        self.current = self.newest;
        self.times[self.current] = (i64::from(high) << 32) | decoder.raw_int32();
        self.set_step(0);
    }
}

/// Decode one block of `count` points. `data` holds at least one raw record.
///
/// Returns the records and how many bytes were read, which exceeds
/// `data.len()` when the block is incomplete.
pub fn decode_chunk(data: &[u8], count: usize, has_gps_time: bool) -> (Vec<u8>, usize) {
    let record_length = POINT10_SIZE + if has_gps_time { GPSTIME_SIZE } else { 0 };
    let mut records = vec![0u8; count * record_length];
    records[..record_length].copy_from_slice(&data[..record_length]);

    let mut decoder = Decoder::new(data, record_length);
    let mut point = Point10::new(&data[..POINT10_SIZE]);
    let mut gps_time = has_gps_time.then(|| GpsTime::new(&data[POINT10_SIZE..record_length]));
    for record in records.chunks_exact_mut(record_length).skip(1) {
        point.next(&mut decoder, record);
        if let Some(gps_time) = &mut gps_time {
            let time = gps_time.next(&mut decoder);
            record[POINT10_SIZE..].copy_from_slice(&time.to_le_bytes());
        }
        if decoder.exhausted() {
            break;
        }
    }
    (records, decoder.position)
}
