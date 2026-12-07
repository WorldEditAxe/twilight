//! SPIR-V binary module parsing (GL_ARB_gl_spirv ingestion). Ports `src/spirv/spirv.ts`.
//!
//! Only the parts of the SPIR-V 1.0-1.6 grammar needed for graphics/compute shaders produced by GLSL front ends
//! (glslang, shaderc) are named here. The enumerant tables keep the TS names (`Op::Load`, `Decoration::SpecId`, ...)
//! as associated constants so that they can be used in patterns.
use std::ops::{Deref, Index};
use std::rc::Rc;

use crate::error::CompileError;

pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// `CompileError::line` of a TS `SpirvError` (as opposed to any other thrown error, reported as an internal error).
pub const SPIRV_ERROR_LINE: i64 = i64::MIN;

/// TS `new SpirvError(msg)`.
pub fn spirv_error(msg: impl Into<String>) -> CompileError {
    CompileError { line: SPIRV_ERROR_LINE, message: msg.into(), internal: false }
}

/// `e instanceof SpirvError`.
pub fn is_spirv_error(e: &CompileError) -> bool {
    e.line == SPIRV_ERROR_LINE
}

/// Operand words of an instruction (shared). Indexing past the end reads 0 (JS: `undefined`, which the frontend
/// treats as an id that does not exist / a zero operand).
#[derive(Clone, Debug)]
pub struct Words(Rc<[u32]>);

static ZERO: u32 = 0;

impl Index<usize> for Words {
    type Output = u32;
    fn index(&self, i: usize) -> &u32 {
        self.0.get(i).unwrap_or(&ZERO)
    }
}

impl Deref for Words {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        &self.0
    }
}

impl From<Vec<u32>> for Words {
    fn from(v: Vec<u32>) -> Words {
        Words(Rc::from(v))
    }
}

impl Words {
    /// `w.subarray(start)`.
    pub fn sub(&self, start: usize) -> &[u32] {
        self.0.get(start..).unwrap_or(&[])
    }
}

#[derive(Clone, Debug)]
pub struct Instruction {
    pub op: u32,
    /// Operand words (everything after the opcode/word-count word).
    pub w: Words,
}

#[derive(Clone, Debug)]
pub struct SpirvModule {
    pub version: u32,
    pub generator: u32,
    pub bound: u32,
    pub instructions: Vec<Instruction>,
}

/// Convert the bytes handed to glShaderBinary into SPIR-V words (handling either endianness).
pub fn spirv_words(data: &[u8], length: Option<i64>) -> Result<Vec<u32>, CompileError> {
    let mut bytes = data;
    if let Some(l) = length {
        if l >= 0 {
            bytes = &data[..(l as usize).min(data.len())];
        }
    }
    if bytes.len() % 4 != 0 {
        return Err(spirv_error("SPIR-V binary length is not a multiple of 4"));
    }
    let mut words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if !words.is_empty() && words[0] != SPIRV_MAGIC {
        // Big-endian module.
        words = bytes.chunks_exact(4).map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]])).collect();
    }
    Ok(words)
}

pub fn parse_spirv(words: &[u32]) -> Result<SpirvModule, CompileError> {
    if words.len() < 5 {
        return Err(spirv_error("SPIR-V module is too short"));
    }
    if words[0] != SPIRV_MAGIC {
        return Err(spirv_error("invalid SPIR-V magic number"));
    }
    let version = words[1];
    let mut instructions = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        let op = words[i] & 0xffff;
        if count == 0 || i + count > words.len() {
            return Err(spirv_error(format!("malformed instruction at word {i}")));
        }
        instructions.push(Instruction { op, w: Words(Rc::from(&words[i + 1..i + count])) });
        i += count;
    }
    Ok(SpirvModule { version, generator: words[2], bound: words[3], instructions })
}

/// Decode a nul-terminated UTF-8 literal string starting at operand word `start`. Returns the string and the next word index.
pub fn read_string(w: &[u32], start: usize) -> (String, usize) {
    let mut bytes: Vec<u8> = Vec::new();
    let mut i = start;
    while i < w.len() {
        let v = w[i];
        let mut done = false;
        for b in 0..4 {
            let c = ((v >> (8 * b)) & 0xff) as u8;
            if c == 0 {
                done = true;
                break;
            }
            bytes.push(c);
        }
        i += 1;
        if done {
            break;
        }
    }
    (String::from_utf8_lossy(&bytes).into_owned(), i)
}

#[allow(non_upper_case_globals, non_snake_case)]
pub struct Op;
#[allow(non_upper_case_globals, dead_code)]
impl Op {
    pub const Nop: u32 = 0;
    pub const Undef: u32 = 1;
    pub const SourceContinued: u32 = 2;
    pub const Source: u32 = 3;
    pub const SourceExtension: u32 = 4;
    pub const Name: u32 = 5;
    pub const MemberName: u32 = 6;
    pub const String: u32 = 7;
    pub const Line: u32 = 8;
    pub const Extension: u32 = 10;
    pub const ExtInstImport: u32 = 11;
    pub const ExtInst: u32 = 12;
    pub const MemoryModel: u32 = 14;
    pub const EntryPoint: u32 = 15;
    pub const ExecutionMode: u32 = 16;
    pub const Capability: u32 = 17;
    pub const TypeVoid: u32 = 19;
    pub const TypeBool: u32 = 20;
    pub const TypeInt: u32 = 21;
    pub const TypeFloat: u32 = 22;
    pub const TypeVector: u32 = 23;
    pub const TypeMatrix: u32 = 24;
    pub const TypeImage: u32 = 25;
    pub const TypeSampler: u32 = 26;
    pub const TypeSampledImage: u32 = 27;
    pub const TypeArray: u32 = 28;
    pub const TypeRuntimeArray: u32 = 29;
    pub const TypeStruct: u32 = 30;
    pub const TypeOpaque: u32 = 31;
    pub const TypePointer: u32 = 32;
    pub const TypeFunction: u32 = 33;
    pub const TypeForwardPointer: u32 = 39;
    pub const ConstantTrue: u32 = 41;
    pub const ConstantFalse: u32 = 42;
    pub const Constant: u32 = 43;
    pub const ConstantComposite: u32 = 44;
    pub const ConstantSampler: u32 = 45;
    pub const ConstantNull: u32 = 46;
    pub const SpecConstantTrue: u32 = 48;
    pub const SpecConstantFalse: u32 = 49;
    pub const SpecConstant: u32 = 50;
    pub const SpecConstantComposite: u32 = 51;
    pub const SpecConstantOp: u32 = 52;
    pub const Function: u32 = 54;
    pub const FunctionParameter: u32 = 55;
    pub const FunctionEnd: u32 = 56;
    pub const FunctionCall: u32 = 57;
    pub const Variable: u32 = 59;
    pub const ImageTexelPointer: u32 = 60;
    pub const Load: u32 = 61;
    pub const Store: u32 = 62;
    pub const CopyMemory: u32 = 63;
    pub const CopyMemorySized: u32 = 64;
    pub const AccessChain: u32 = 65;
    pub const InBoundsAccessChain: u32 = 66;
    pub const PtrAccessChain: u32 = 67;
    pub const ArrayLength: u32 = 68;
    pub const InBoundsPtrAccessChain: u32 = 70;
    pub const Decorate: u32 = 71;
    pub const MemberDecorate: u32 = 72;
    pub const DecorationGroup: u32 = 73;
    pub const GroupDecorate: u32 = 74;
    pub const GroupMemberDecorate: u32 = 75;
    pub const VectorExtractDynamic: u32 = 77;
    pub const VectorInsertDynamic: u32 = 78;
    pub const VectorShuffle: u32 = 79;
    pub const CompositeConstruct: u32 = 80;
    pub const CompositeExtract: u32 = 81;
    pub const CompositeInsert: u32 = 82;
    pub const CopyObject: u32 = 83;
    pub const Transpose: u32 = 84;
    pub const SampledImage: u32 = 86;
    pub const ImageSampleImplicitLod: u32 = 87;
    pub const ImageSampleExplicitLod: u32 = 88;
    pub const ImageSampleDrefImplicitLod: u32 = 89;
    pub const ImageSampleDrefExplicitLod: u32 = 90;
    pub const ImageSampleProjImplicitLod: u32 = 91;
    pub const ImageSampleProjExplicitLod: u32 = 92;
    pub const ImageSampleProjDrefImplicitLod: u32 = 93;
    pub const ImageSampleProjDrefExplicitLod: u32 = 94;
    pub const ImageFetch: u32 = 95;
    pub const ImageGather: u32 = 96;
    pub const ImageDrefGather: u32 = 97;
    pub const ImageRead: u32 = 98;
    pub const ImageWrite: u32 = 99;
    pub const Image: u32 = 100;
    pub const ImageQueryFormat: u32 = 101;
    pub const ImageQueryOrder: u32 = 102;
    pub const ImageQuerySizeLod: u32 = 103;
    pub const ImageQuerySize: u32 = 104;
    pub const ImageQueryLod: u32 = 105;
    pub const ImageQueryLevels: u32 = 106;
    pub const ImageQuerySamples: u32 = 107;
    pub const ConvertFToU: u32 = 109;
    pub const ConvertFToS: u32 = 110;
    pub const ConvertSToF: u32 = 111;
    pub const ConvertUToF: u32 = 112;
    pub const UConvert: u32 = 113;
    pub const SConvert: u32 = 114;
    pub const FConvert: u32 = 115;
    pub const QuantizeToF16: u32 = 116;
    pub const ConvertPtrToU: u32 = 117;
    pub const ConvertUToPtr: u32 = 120;
    pub const Bitcast: u32 = 124;
    pub const SNegate: u32 = 126;
    pub const FNegate: u32 = 127;
    pub const IAdd: u32 = 128;
    pub const FAdd: u32 = 129;
    pub const ISub: u32 = 130;
    pub const FSub: u32 = 131;
    pub const IMul: u32 = 132;
    pub const FMul: u32 = 133;
    pub const UDiv: u32 = 134;
    pub const SDiv: u32 = 135;
    pub const FDiv: u32 = 136;
    pub const UMod: u32 = 137;
    pub const SRem: u32 = 138;
    pub const SMod: u32 = 139;
    pub const FRem: u32 = 140;
    pub const FMod: u32 = 141;
    pub const VectorTimesScalar: u32 = 142;
    pub const MatrixTimesScalar: u32 = 143;
    pub const VectorTimesMatrix: u32 = 144;
    pub const MatrixTimesVector: u32 = 145;
    pub const MatrixTimesMatrix: u32 = 146;
    pub const OuterProduct: u32 = 147;
    pub const Dot: u32 = 148;
    pub const IAddCarry: u32 = 149;
    pub const ISubBorrow: u32 = 150;
    pub const UMulExtended: u32 = 151;
    pub const SMulExtended: u32 = 152;
    pub const Any: u32 = 154;
    pub const All: u32 = 155;
    pub const IsNan: u32 = 156;
    pub const IsInf: u32 = 157;
    pub const IsFinite: u32 = 158;
    pub const IsNormal: u32 = 159;
    pub const SignBitSet: u32 = 160;
    pub const LogicalEqual: u32 = 164;
    pub const LogicalNotEqual: u32 = 165;
    pub const LogicalOr: u32 = 166;
    pub const LogicalAnd: u32 = 167;
    pub const LogicalNot: u32 = 168;
    pub const Select: u32 = 169;
    pub const PtrEqual: u32 = 401;
    pub const PtrNotEqual: u32 = 402;
    pub const PtrDiff: u32 = 403;
    pub const IEqual: u32 = 170;
    pub const INotEqual: u32 = 171;
    pub const UGreaterThan: u32 = 172;
    pub const SGreaterThan: u32 = 173;
    pub const UGreaterThanEqual: u32 = 174;
    pub const SGreaterThanEqual: u32 = 175;
    pub const ULessThan: u32 = 176;
    pub const SLessThan: u32 = 177;
    pub const ULessThanEqual: u32 = 178;
    pub const SLessThanEqual: u32 = 179;
    pub const FOrdEqual: u32 = 180;
    pub const FUnordEqual: u32 = 181;
    pub const FOrdNotEqual: u32 = 182;
    pub const FUnordNotEqual: u32 = 183;
    pub const FOrdLessThan: u32 = 184;
    pub const FUnordLessThan: u32 = 185;
    pub const FOrdGreaterThan: u32 = 186;
    pub const FUnordGreaterThan: u32 = 187;
    pub const FOrdLessThanEqual: u32 = 188;
    pub const FUnordLessThanEqual: u32 = 189;
    pub const FOrdGreaterThanEqual: u32 = 190;
    pub const FUnordGreaterThanEqual: u32 = 191;
    pub const ShiftRightLogical: u32 = 194;
    pub const ShiftRightArithmetic: u32 = 195;
    pub const ShiftLeftLogical: u32 = 196;
    pub const BitwiseOr: u32 = 197;
    pub const BitwiseXor: u32 = 198;
    pub const BitwiseAnd: u32 = 199;
    pub const Not: u32 = 200;
    pub const BitFieldInsert: u32 = 201;
    pub const BitFieldSExtract: u32 = 202;
    pub const BitFieldUExtract: u32 = 203;
    pub const BitReverse: u32 = 204;
    pub const BitCount: u32 = 205;
    pub const DPdx: u32 = 207;
    pub const DPdy: u32 = 208;
    pub const Fwidth: u32 = 209;
    pub const DPdxFine: u32 = 210;
    pub const DPdyFine: u32 = 211;
    pub const FwidthFine: u32 = 212;
    pub const DPdxCoarse: u32 = 213;
    pub const DPdyCoarse: u32 = 214;
    pub const FwidthCoarse: u32 = 215;
    pub const EmitVertex: u32 = 218;
    pub const EndPrimitive: u32 = 219;
    pub const EmitStreamVertex: u32 = 220;
    pub const EndStreamPrimitive: u32 = 221;
    pub const ControlBarrier: u32 = 224;
    pub const MemoryBarrier: u32 = 225;
    pub const AtomicLoad: u32 = 227;
    pub const AtomicStore: u32 = 228;
    pub const AtomicExchange: u32 = 229;
    pub const AtomicCompareExchange: u32 = 230;
    pub const AtomicCompareExchangeWeak: u32 = 231;
    pub const AtomicIIncrement: u32 = 232;
    pub const AtomicIDecrement: u32 = 233;
    pub const AtomicIAdd: u32 = 234;
    pub const AtomicISub: u32 = 235;
    pub const AtomicSMin: u32 = 236;
    pub const AtomicUMin: u32 = 237;
    pub const AtomicSMax: u32 = 238;
    pub const AtomicUMax: u32 = 239;
    pub const AtomicAnd: u32 = 240;
    pub const AtomicOr: u32 = 241;
    pub const AtomicXor: u32 = 242;
    /// SPV_EXT_shader_atomic_float_min_max and SPV_EXT_shader_atomic_float_add.
    pub const AtomicFMinEXT: u32 = 5614;
    pub const AtomicFMaxEXT: u32 = 5615;
    pub const AtomicFAddEXT: u32 = 6035;
    pub const Phi: u32 = 245;
    pub const LoopMerge: u32 = 246;
    pub const SelectionMerge: u32 = 247;
    pub const Label: u32 = 248;
    pub const Branch: u32 = 249;
    pub const BranchConditional: u32 = 250;
    pub const Switch: u32 = 251;
    pub const Kill: u32 = 252;
    pub const Return: u32 = 253;
    pub const ReturnValue: u32 = 254;
    pub const Unreachable: u32 = 255;
    pub const LifetimeStart: u32 = 256;
    pub const LifetimeStop: u32 = 257;
    pub const ImageSparseSampleImplicitLod: u32 = 305;
    pub const ImageSparseSampleExplicitLod: u32 = 306;
    pub const ImageSparseSampleDrefImplicitLod: u32 = 307;
    pub const ImageSparseSampleDrefExplicitLod: u32 = 308;
    pub const ImageSparseSampleProjImplicitLod: u32 = 309;
    pub const ImageSparseSampleProjExplicitLod: u32 = 310;
    pub const ImageSparseSampleProjDrefImplicitLod: u32 = 311;
    pub const ImageSparseSampleProjDrefExplicitLod: u32 = 312;
    pub const ImageSparseFetch: u32 = 313;
    pub const ImageSparseGather: u32 = 314;
    pub const ImageSparseDrefGather: u32 = 315;
    pub const ImageSparseTexelsResident: u32 = 316;
    pub const ImageSparseRead: u32 = 320;
    pub const NoLine: u32 = 317;
    pub const ModuleProcessed: u32 = 330;
    pub const ExecutionModeId: u32 = 331;
    pub const DecorateId: u32 = 332;
    pub const GroupNonUniformElect: u32 = 333;
    pub const GroupNonUniformAll: u32 = 334;
    pub const GroupNonUniformAny: u32 = 335;
    pub const GroupNonUniformAllEqual: u32 = 336;
    pub const GroupNonUniformBroadcast: u32 = 337;
    pub const GroupNonUniformBroadcastFirst: u32 = 338;
    pub const GroupNonUniformBallot: u32 = 339;
    pub const GroupNonUniformInverseBallot: u32 = 340;
    pub const GroupNonUniformBallotBitExtract: u32 = 341;
    pub const GroupNonUniformBallotBitCount: u32 = 342;
    pub const GroupNonUniformBallotFindLSB: u32 = 343;
    pub const GroupNonUniformBallotFindMSB: u32 = 344;
    pub const GroupNonUniformShuffle: u32 = 345;
    pub const GroupNonUniformShuffleXor: u32 = 346;
    pub const GroupNonUniformShuffleUp: u32 = 347;
    pub const GroupNonUniformShuffleDown: u32 = 348;
    pub const GroupNonUniformIAdd: u32 = 349;
    pub const GroupNonUniformFAdd: u32 = 350;
    pub const GroupNonUniformIMul: u32 = 351;
    pub const GroupNonUniformFMul: u32 = 352;
    pub const GroupNonUniformSMin: u32 = 353;
    pub const GroupNonUniformUMin: u32 = 354;
    pub const GroupNonUniformFMin: u32 = 355;
    pub const GroupNonUniformSMax: u32 = 356;
    pub const GroupNonUniformUMax: u32 = 357;
    pub const GroupNonUniformFMax: u32 = 358;
    pub const GroupNonUniformBitwiseAnd: u32 = 359;
    pub const GroupNonUniformBitwiseOr: u32 = 360;
    pub const GroupNonUniformBitwiseXor: u32 = 361;
    pub const GroupNonUniformLogicalAnd: u32 = 362;
    pub const GroupNonUniformLogicalOr: u32 = 363;
    pub const GroupNonUniformLogicalXor: u32 = 364;
    pub const GroupNonUniformQuadBroadcast: u32 = 365;
    pub const GroupNonUniformQuadSwap: u32 = 366;
    pub const CopyLogical: u32 = 400;
    pub const SDot: u32 = 4450;
    pub const UDot: u32 = 4451;
    pub const SUDot: u32 = 4452;
    pub const SDotAccSat: u32 = 4453;
    pub const UDotAccSat: u32 = 4454;
    pub const SUDotAccSat: u32 = 4455;
    pub const GroupNonUniformPartitionNV: u32 = 5296;
    // SPV_AMD_shader_ballot (the group operations of the invocations that run) and SPV_AMD_shader_fragment_mask
    pub const GroupIAddNonUniformAMD: u32 = 5000;
    pub const GroupFAddNonUniformAMD: u32 = 5001;
    pub const GroupFMinNonUniformAMD: u32 = 5002;
    pub const GroupUMinNonUniformAMD: u32 = 5003;
    pub const GroupSMinNonUniformAMD: u32 = 5004;
    pub const GroupFMaxNonUniformAMD: u32 = 5005;
    pub const GroupUMaxNonUniformAMD: u32 = 5006;
    pub const GroupSMaxNonUniformAMD: u32 = 5007;
    pub const FragmentMaskFetchAMD: u32 = 5011;
    pub const FragmentFetchAMD: u32 = 5012;
    pub const GroupNonUniformRotateKHR: u32 = 4431;
    // SPV_KHR_shader_ballot and SPV_KHR_subgroup_vote: the operations of GL_ARB_shader_ballot and GL_ARB_shader_group_vote.
    pub const SubgroupBallotKHR: u32 = 4421;
    // SPV_KHR_fma
    pub const FmaKHR: u32 = 4427;
    // SPV_EXT_split_barrier
    pub const ControlBarrierArriveEXT: u32 = 6142;
    pub const ControlBarrierWaitEXT: u32 = 6143;
    // SPV_KHR_quad_control
    pub const GroupNonUniformQuadAllKHR: u32 = 5110;
    pub const GroupNonUniformQuadAnyKHR: u32 = 5111;
    // SPV_EXT_replicated_composites
    pub const ConstantCompositeReplicateEXT: u32 = 4461;
    pub const SpecConstantCompositeReplicateEXT: u32 = 4462;
    pub const CompositeConstructReplicateEXT: u32 = 4463;
    pub const SubgroupFirstInvocationKHR: u32 = 4422;
    pub const SubgroupAllKHR: u32 = 4428;
    pub const SubgroupAnyKHR: u32 = 4429;
    pub const SubgroupAllEqualKHR: u32 = 4430;
    pub const SubgroupReadInvocationKHR: u32 = 4432;
    // SPV_EXT_long_vector (OpTypeCooperativeVectorNV is the same instruction)
    pub const TypeVectorIdEXT: u32 = 5288;
    // SPV_NV_cooperative_vector
    pub const CooperativeVectorMatrixMulNV: u32 = 5289;
    pub const CooperativeVectorOuterProductAccumulateNV: u32 = 5290;
    pub const CooperativeVectorReduceSumAccumulateNV: u32 = 5291;
    pub const CooperativeVectorMatrixMulAddNV: u32 = 5292;
    pub const CooperativeVectorLoadNV: u32 = 5302;
    // SPV_NV_raw_access_chains
    pub const RawAccessChainNV: u32 = 5398;
    pub const CooperativeVectorStoreNV: u32 = 5303;
    pub const TypeCooperativeMatrixKHR: u32 = 4456;
    pub const CooperativeMatrixLoadKHR: u32 = 4457;
    pub const CooperativeMatrixStoreKHR: u32 = 4458;
    pub const CooperativeMatrixMulAddKHR: u32 = 4459;
    pub const CooperativeMatrixLengthKHR: u32 = 4460;
    pub const TypeCooperativeMatrixNV: u32 = 5358;
    pub const CooperativeMatrixLoadNV: u32 = 5359;
    pub const CooperativeMatrixStoreNV: u32 = 5360;
    pub const CooperativeMatrixMulAddNV: u32 = 5361;
    pub const CooperativeMatrixLengthNV: u32 = 5362;
    pub const CooperativeMatrixConvertUseEXT: u32 = 5293;
    pub const CooperativeMatrixGetCoordinateEXT: u32 = 5363;
    pub const CooperativeMatrixReduceEXT: u32 = 5366;
    pub const CooperativeMatrixPerElementOpEXT: u32 = 5369;
    // SPV_KHR_untyped_pointers
    pub const TypeUntypedPointerKHR: u32 = 4417;
    pub const UntypedVariableKHR: u32 = 4418;
    pub const UntypedAccessChainKHR: u32 = 4419;
    pub const UntypedInBoundsAccessChainKHR: u32 = 4420;
    pub const UntypedPtrAccessChainKHR: u32 = 4423;
    pub const UntypedInBoundsPtrAccessChainKHR: u32 = 4424;
    pub const UntypedArrayLengthKHR: u32 = 4425;
    pub const UntypedPrefetchKHR: u32 = 4426;
    // SPV_EXT_descriptor_heap
    pub const TypeBufferEXT: u32 = 5115;
    pub const BufferPointerEXT: u32 = 5119;
    pub const UntypedImageTexelPointerEXT: u32 = 5126;
    pub const MemberDecorateIdEXT: u32 = 5127;
    pub const ConstantSizeOfEXT: u32 = 5129;
    pub const AssumeTrueKHR: u32 = 5630;
    // SPV_ARM_tensors
    pub const TypeTensorARM: u32 = 4163;
    pub const TensorReadARM: u32 = 4164;
    pub const TensorWriteARM: u32 = 4165;
    pub const TensorQuerySizeARM: u32 = 4166;
    // SPV_ARM_graph
    pub const GraphConstantARM: u32 = 4181;
    pub const GraphEntryPointARM: u32 = 4182;
    pub const GraphARM: u32 = 4183;
    pub const GraphInputARM: u32 = 4184;
    pub const GraphSetOutputARM: u32 = 4185;
    pub const GraphEndARM: u32 = 4186;
    pub const TypeGraphARM: u32 = 4190;
    // SPV_QCOM_image_processing and SPV_QCOM_image_processing2
    pub const ImageSampleWeightedQCOM: u32 = 4480;
    pub const ImageBoxFilterQCOM: u32 = 4481;
    pub const ImageBlockMatchSSDQCOM: u32 = 4482;
    pub const ImageBlockMatchSADQCOM: u32 = 4483;
    pub const ImageBlockMatchWindowSSDQCOM: u32 = 4500;
    pub const ImageBlockMatchWindowSADQCOM: u32 = 4501;
    pub const ImageBlockMatchGatherSSDQCOM: u32 = 4502;
    pub const ImageBlockMatchGatherSADQCOM: u32 = 4503;
    pub const ExpectKHR: u32 = 5631;
    pub const TerminateInvocation: u32 = 4416;
    pub const DemoteToHelperInvocation: u32 = 5380;
    pub const IsHelperInvocationEXT: u32 = 5381;
    pub const ReadClockKHR: u32 = 5056;
    pub const ConstantDataKHR: u32 = 5147;
    pub const SpecConstantDataKHR: u32 = 5148;
    pub const AbortKHR: u32 = 5121;
    // SPV_EXT_ocp_microscaling_types.
    pub const BitcastExtractEXT: u32 = 4195;
    // SPV_EXT_shader_tile_image.
    // SPV_EXT_fragment_shader_interlock.
    pub const BeginInvocationInterlockEXT: u32 = 5364;
    pub const EndInvocationInterlockEXT: u32 = 5365;
    pub const ColorAttachmentReadEXT: u32 = 4160;
    pub const DepthAttachmentReadEXT: u32 = 4161;
    pub const StencilAttachmentReadEXT: u32 = 4162;
    pub const DecorateString: u32 = 5632;
    pub const MemberDecorateString: u32 = 5633;
    // SPV_EXT_mesh_shader.
    pub const EmitMeshTasksEXT: u32 = 5294;
    pub const SetMeshOutputsEXT: u32 = 5295;
}

#[allow(non_upper_case_globals, non_snake_case)]
pub struct Decoration;
#[allow(non_upper_case_globals, dead_code)]
impl Decoration {
    pub const SpecId: u32 = 1;
    pub const Block: u32 = 2;
    pub const BufferBlock: u32 = 3;
    pub const RowMajor: u32 = 4;
    pub const ColMajor: u32 = 5;
    pub const ArrayStride: u32 = 6;
    pub const MatrixStride: u32 = 7;
    pub const BuiltIn: u32 = 11;
    pub const NoPerspective: u32 = 13;
    pub const Flat: u32 = 14;
    pub const Patch: u32 = 15;
    pub const Centroid: u32 = 16;
    pub const Sample: u32 = 17;
    pub const Invariant: u32 = 18;
    pub const Restrict: u32 = 19;
    pub const Aliased: u32 = 20;
    pub const Volatile: u32 = 21;
    pub const Coherent: u32 = 23;
    pub const NonWritable: u32 = 24;
    pub const NonReadable: u32 = 25;
    pub const Stream: u32 = 29;
    pub const Location: u32 = 30;
    pub const Component: u32 = 31;
    pub const Index: u32 = 32;
    pub const Binding: u32 = 33;
    pub const DescriptorSet: u32 = 34;
    pub const Offset: u32 = 35;
    pub const FPRoundingMode: u32 = 39;
    pub const FPFastMathMode: u32 = 40;
    pub const SaturatedToLargestFloat8NormalConversionEXT: u32 = 4216;
    pub const PerVertexKHR: u32 = 5285;
    // SPV_EXT_mesh_shader: a mesh output (and the fragment input it feeds) with one value for each primitive.
    pub const PerPrimitiveEXT: u32 = 5271;
    // SPV_NV_mesh_shader: a variable a task shader hands to the mesh shaders it launches.
    pub const PerTaskNV: u32 = 5273;
    pub const ExplicitInterpAMD: u32 = 4999;
    pub const CooperativeMatrixTransposeEXT: u32 = 5440;
    pub const NoContraction: u32 = 42;
    pub const InputAttachmentIndex: u32 = 43;
    // SPV_QCOM_image_processing and SPV_QCOM_image_processing2: markers of the descriptors the operations read.
    pub const WeightTextureQCOM: u32 = 4487;
    pub const BlockMatchTextureQCOM: u32 = 4488;
    pub const BlockMatchSamplerQCOM: u32 = 4499;
    pub const XfbBuffer: u32 = 36;
    pub const XfbStride: u32 = 37;
    pub const RestrictPointer: u32 = 5355;
    pub const AliasedPointer: u32 = 5356;
    // SPV_NV_push_constant_bank: the bank of a push constant block, and the byte of the bank its first member is at (on a member:
    // the byte of that member, instead of its `Offset`).
    pub const BankNV: u32 = 5397;
    pub const MemberOffsetNV: u32 = 5358;
    // SPV_EXT_descriptor_heap: a stride or an offset given by the id of a constant.
    pub const ArrayStrideIdEXT: u32 = 5124;
    pub const OffsetIdEXT: u32 = 5125;
}

#[allow(non_upper_case_globals, non_snake_case)]
pub struct BuiltIn;
#[allow(non_upper_case_globals, dead_code)]
impl BuiltIn {
    pub const Position: u32 = 0;
    pub const PointSize: u32 = 1;
    pub const ClipDistance: u32 = 3;
    pub const CullDistance: u32 = 4;
    pub const VertexId: u32 = 5;
    pub const InstanceId: u32 = 6;
    pub const PrimitiveId: u32 = 7;
    pub const InvocationId: u32 = 8;
    pub const Layer: u32 = 9;
    pub const ViewportIndex: u32 = 10;
    pub const TessLevelOuter: u32 = 11;
    pub const TessLevelInner: u32 = 12;
    pub const TessCoord: u32 = 13;
    pub const PatchVertices: u32 = 14;
    pub const FragCoord: u32 = 15;
    pub const PointCoord: u32 = 16;
    pub const FrontFacing: u32 = 17;
    pub const SampleId: u32 = 18;
    pub const SamplePosition: u32 = 19;
    pub const SampleMask: u32 = 20;
    pub const FragDepth: u32 = 22;
    pub const HelperInvocation: u32 = 23;
    pub const NumWorkgroups: u32 = 24;
    pub const WorkgroupSize: u32 = 25;
    pub const WorkgroupId: u32 = 26;
    pub const LocalInvocationId: u32 = 27;
    pub const GlobalInvocationId: u32 = 28;
    pub const LocalInvocationIndex: u32 = 29;
    pub const VertexIndex: u32 = 42;
    pub const InstanceIndex: u32 = 43;
    pub const SubgroupSize: u32 = 36;
    pub const NumSubgroups: u32 = 38;
    pub const SubgroupId: u32 = 40;
    pub const SubgroupLocalInvocationId: u32 = 41;
    pub const SubgroupEqMask: u32 = 4416;
    pub const SubgroupGeMask: u32 = 4417;
    pub const SubgroupGtMask: u32 = 4418;
    pub const SubgroupLeMask: u32 = 4419;
    pub const SubgroupLtMask: u32 = 4420;
    pub const PrimitiveShadingRateKHR: u32 = 4432;
    pub const ShadingRateKHR: u32 = 4444;
    pub const FragStencilRefEXT: u32 = 5014;
    pub const BaryCoordKHR: u32 = 5286;
    pub const BaryCoordNoPerspKHR: u32 = 5287;
    // SPV_AMD_shader_explicit_vertex_parameter
    pub const BaryCoordNoPerspAMD: u32 = 4992;
    pub const BaryCoordNoPerspCentroidAMD: u32 = 4993;
    pub const BaryCoordNoPerspSampleAMD: u32 = 4994;
    pub const BaryCoordSmoothAMD: u32 = 4995;
    pub const BaryCoordSmoothCentroidAMD: u32 = 4996;
    pub const BaryCoordSmoothSampleAMD: u32 = 4997;
    pub const FullyCoveredEXT: u32 = 5264;
    pub const FragSizeEXT: u32 = 5292;
    // VK_NV_shader_sm_builtins
    pub const WarpsPerSMNV: u32 = 5374;
    pub const SMCountNV: u32 = 5375;
    pub const WarpIDNV: u32 = 5376;
    pub const SMIDNV: u32 = 5377;
    // Not SPIR-V's: the Input variable the long vector pass adds, zero at run time and not known to be by the driver's compiler.
    pub const TwilightOpaqueZero: u32 = 0x7ffe_0000;
    pub const FragInvocationCountEXT: u32 = 5293;
    pub const BaseVertex: u32 = 4424;
    pub const BaseInstance: u32 = 4425;
    pub const DrawIndex: u32 = 4426;
    pub const DeviceIndex: u32 = 4438;
    pub const ViewIndex: u32 = 4440;
    // SPV_EXT_descriptor_heap: the variables that stand for the heaps.
    pub const SamplerHeapEXT: u32 = 5122;
    pub const ResourceHeapEXT: u32 = 5123;
    // SPV_EXT_mesh_shader: the indices of the primitives a mesh shader outputs, and the primitive it culls.
    pub const PrimitivePointIndicesEXT: u32 = 5294;
    pub const PrimitiveLineIndicesEXT: u32 = 5295;
    pub const PrimitiveTriangleIndicesEXT: u32 = 5296;
    pub const CullPrimitiveEXT: u32 = 5299;
    // SPV_NV_mesh_shader: the number of mesh workgroups a task workgroup launches, and the number and the (flat) indices of the
    // primitives a mesh shader outputs; and the built-ins of NV_viewport_array2 and the per-view attributes the mesh outputs may have.
    pub const ViewportMaskNV: u32 = 5253;
    pub const PositionPerViewNV: u32 = 5261;
    pub const ViewportMaskPerViewNV: u32 = 5262;
    pub const TaskCountNV: u32 = 5274;
    pub const PrimitiveCountNV: u32 = 5275;
    pub const PrimitiveIndicesNV: u32 = 5276;
    pub const ClipDistancePerViewNV: u32 = 5277;
    pub const CullDistancePerViewNV: u32 = 5278;
    pub const LayerPerViewNV: u32 = 5279;
}

#[allow(non_upper_case_globals, non_snake_case)]
pub struct StorageClass;
#[allow(non_upper_case_globals, dead_code)]
impl StorageClass {
    pub const UniformConstant: u32 = 0;
    pub const Input: u32 = 1;
    pub const Uniform: u32 = 2;
    pub const Output: u32 = 3;
    pub const Workgroup: u32 = 4;
    pub const CrossWorkgroup: u32 = 5;
    pub const Private: u32 = 6;
    pub const Function: u32 = 7;
    pub const Generic: u32 = 8;
    pub const PushConstant: u32 = 9;
    pub const AtomicCounter: u32 = 10;
    pub const Image: u32 = 11;
    pub const StorageBuffer: u32 = 12;
    pub const PhysicalStorageBuffer: u32 = 5349;
    pub const TileImageEXT: u32 = 4172;
    // SPV_EXT_mesh_shader: the payload a task shader hands to its mesh shaders.
    pub const TaskPayloadWorkgroupEXT: u32 = 5402;
}

#[allow(non_upper_case_globals, non_snake_case)]
pub struct ExecutionModel;
#[allow(non_upper_case_globals, dead_code)]
impl ExecutionModel {
    pub const Vertex: u32 = 0;
    pub const TessellationControl: u32 = 1;
    pub const TessellationEvaluation: u32 = 2;
    pub const Geometry: u32 = 3;
    pub const Fragment: u32 = 4;
    pub const GLCompute: u32 = 5;
    // SPV_EXT_mesh_shader.
    pub const TaskEXT: u32 = 5364;
    pub const MeshEXT: u32 = 5365;
    // SPV_NV_mesh_shader.
    pub const TaskNV: u32 = 5267;
    pub const MeshNV: u32 = 5268;
}

#[allow(non_upper_case_globals, non_snake_case)]
pub struct ExecutionMode;
#[allow(non_upper_case_globals, dead_code)]
impl ExecutionMode {
    pub const Invocations: u32 = 0;
    pub const SpacingEqual: u32 = 1;
    pub const SpacingFractionalEven: u32 = 2;
    pub const SpacingFractionalOdd: u32 = 3;
    pub const VertexOrderCw: u32 = 4;
    pub const VertexOrderCcw: u32 = 5;
    pub const PixelCenterInteger: u32 = 6;
    pub const OriginUpperLeft: u32 = 7;
    pub const OriginLowerLeft: u32 = 8;
    pub const EarlyFragmentTests: u32 = 9;
    pub const PointMode: u32 = 10;
    pub const Xfb: u32 = 11;
    pub const DepthReplacing: u32 = 12;
    pub const LocalSize: u32 = 17;
    pub const InputPoints: u32 = 19;
    pub const InputLines: u32 = 20;
    pub const InputLinesAdjacency: u32 = 21;
    pub const Triangles: u32 = 22;
    pub const InputTrianglesAdjacency: u32 = 23;
    pub const Quads: u32 = 24;
    pub const Isolines: u32 = 25;
    pub const OutputVertices: u32 = 26;
    pub const OutputPoints: u32 = 27;
    pub const OutputLineStrip: u32 = 28;
    pub const OutputTriangleStrip: u32 = 29;
    pub const LocalSizeId: u32 = 38;
    // SPV_EXT_mesh_shader: the primitives (and their number) a mesh shader outputs at most.
    pub const OutputLinesEXT: u32 = 5269;
    pub const OutputPrimitivesEXT: u32 = 5270;
    pub const OutputTrianglesEXT: u32 = 5298;
    // SPV_KHR_compute_shader_derivatives.
    pub const DerivativeGroupQuadsKHR: u32 = 5289;
    pub const MaximallyReconvergesKHR: u32 = 6023;
    pub const DerivativeGroupLinearKHR: u32 = 5290;
    pub const PostDepthCoverage: u32 = 4446;
    pub const EarlyAndLateFragmentTestsAMD: u32 = 5017;
    // SPV_EXT_shader_tile_image: the reads of the attachment do not see the writes of the primitives before it in the draw.
    pub const PixelInterlockOrderedEXT: u32 = 5366;
    pub const PixelInterlockUnorderedEXT: u32 = 5367;
    pub const SampleInterlockOrderedEXT: u32 = 5368;
    pub const SampleInterlockUnorderedEXT: u32 = 5369;
    pub const ShadingRateInterlockOrderedEXT: u32 = 5370;
    pub const ShadingRateInterlockUnorderedEXT: u32 = 5371;
    pub const NonCoherentColorAttachmentReadEXT: u32 = 4169;
    pub const NonCoherentDepthAttachmentReadEXT: u32 = 4170;
    pub const NonCoherentStencilAttachmentReadEXT: u32 = 4171;
    pub const DenormPreserve: u32 = 4459;
    pub const DenormFlushToZero: u32 = 4460;
    pub const SignedZeroInfNanPreserve: u32 = 4461;
    pub const RoundingModeRTE: u32 = 4462;
    pub const RoundingModeRTZ: u32 = 4463;
    pub const FPFastMathDefault: u32 = 6028;
}

#[allow(non_upper_case_globals, non_snake_case)]
pub struct Dim;
#[allow(non_upper_case_globals, dead_code)]
impl Dim {
    pub const D1: u32 = 0;
    pub const D2: u32 = 1;
    pub const D3: u32 = 2;
    pub const Cube: u32 = 3;
    pub const Rect: u32 = 4;
    pub const Buffer: u32 = 5;
    pub const SubpassData: u32 = 6;
    pub const TileImageDataEXT: u32 = 4173;
}

#[allow(non_upper_case_globals, non_snake_case)]
pub struct ImageOperands;
#[allow(non_upper_case_globals, dead_code)]
impl ImageOperands {
    pub const Bias: u32 = 1;
    pub const Lod: u32 = 2;
    pub const Grad: u32 = 4;
    pub const ConstOffset: u32 = 8;
    pub const Offset: u32 = 16;
    pub const ConstOffsets: u32 = 32;
    pub const Sample: u32 = 64;
    pub const MinLod: u32 = 128;
    pub const MakeTexelAvailable: u32 = 256;
    pub const MakeTexelVisible: u32 = 512;
    pub const NonPrivateTexel: u32 = 1024;
    pub const VolatileTexel: u32 = 2048;
    pub const SignExtend: u32 = 4096;
    pub const ZeroExtend: u32 = 8192;
    pub const Nontemporal: u32 = 16384;
    pub const Offsets: u32 = 65536;
}

#[allow(non_upper_case_globals, non_snake_case)]
pub struct GLSLstd450;
#[allow(non_upper_case_globals, dead_code)]
impl GLSLstd450 {
    pub const Round: u32 = 1;
    pub const RoundEven: u32 = 2;
    pub const Trunc: u32 = 3;
    pub const FAbs: u32 = 4;
    pub const SAbs: u32 = 5;
    pub const FSign: u32 = 6;
    pub const SSign: u32 = 7;
    pub const Floor: u32 = 8;
    pub const Ceil: u32 = 9;
    pub const Fract: u32 = 10;
    pub const Radians: u32 = 11;
    pub const Degrees: u32 = 12;
    pub const Sin: u32 = 13;
    pub const Cos: u32 = 14;
    pub const Tan: u32 = 15;
    pub const Asin: u32 = 16;
    pub const Acos: u32 = 17;
    pub const Atan: u32 = 18;
    pub const Sinh: u32 = 19;
    pub const Cosh: u32 = 20;
    pub const Tanh: u32 = 21;
    pub const Asinh: u32 = 22;
    pub const Acosh: u32 = 23;
    pub const Atanh: u32 = 24;
    pub const Atan2: u32 = 25;
    pub const Pow: u32 = 26;
    pub const Exp: u32 = 27;
    pub const Log: u32 = 28;
    pub const Exp2: u32 = 29;
    pub const Log2: u32 = 30;
    pub const Sqrt: u32 = 31;
    pub const InverseSqrt: u32 = 32;
    pub const Determinant: u32 = 33;
    pub const MatrixInverse: u32 = 34;
    pub const Modf: u32 = 35;
    pub const ModfStruct: u32 = 36;
    pub const FMin: u32 = 37;
    pub const UMin: u32 = 38;
    pub const SMin: u32 = 39;
    pub const FMax: u32 = 40;
    pub const UMax: u32 = 41;
    pub const SMax: u32 = 42;
    pub const FClamp: u32 = 43;
    pub const UClamp: u32 = 44;
    pub const SClamp: u32 = 45;
    pub const FMix: u32 = 46;
    pub const IMix: u32 = 47;
    pub const Step: u32 = 48;
    pub const SmoothStep: u32 = 49;
    pub const Fma: u32 = 50;
    pub const Frexp: u32 = 51;
    pub const FrexpStruct: u32 = 52;
    pub const Ldexp: u32 = 53;
    pub const PackSnorm4x8: u32 = 54;
    pub const PackUnorm4x8: u32 = 55;
    pub const PackSnorm2x16: u32 = 56;
    pub const PackUnorm2x16: u32 = 57;
    pub const PackHalf2x16: u32 = 58;
    pub const PackDouble2x32: u32 = 59;
    pub const UnpackSnorm2x16: u32 = 60;
    pub const UnpackUnorm2x16: u32 = 61;
    pub const UnpackHalf2x16: u32 = 62;
    pub const UnpackSnorm4x8: u32 = 63;
    pub const UnpackUnorm4x8: u32 = 64;
    pub const UnpackDouble2x32: u32 = 65;
    pub const Length: u32 = 66;
    pub const Distance: u32 = 67;
    pub const Cross: u32 = 68;
    pub const Normalize: u32 = 69;
    pub const FaceForward: u32 = 70;
    pub const Reflect: u32 = 71;
    pub const Refract: u32 = 72;
    pub const FindILsb: u32 = 73;
    pub const FindSMsb: u32 = 74;
    pub const FindUMsb: u32 = 75;
    pub const InterpolateAtCentroid: u32 = 76;
    pub const InterpolateAtSample: u32 = 77;
    pub const InterpolateAtOffset: u32 = 78;
    pub const NMin: u32 = 79;
    pub const NMax: u32 = 80;
    pub const NClamp: u32 = 81;
}

/// SPIR-V ImageFormat enumerant -> GLSL layout qualifier name.
pub fn image_format_name(f: u32) -> Option<&'static str> {
    Some(match f {
        1 => "rgba32f",
        2 => "rgba16f",
        3 => "r32f",
        4 => "rgba8",
        5 => "rgba8_snorm",
        6 => "rg32f",
        7 => "rg16f",
        8 => "r11f_g11f_b10f",
        9 => "r16f",
        10 => "rgba16",
        11 => "rgb10_a2",
        12 => "rg16",
        13 => "rg8",
        14 => "r16",
        15 => "r8",
        16 => "rgba16_snorm",
        17 => "rg16_snorm",
        18 => "rg8_snorm",
        19 => "r16_snorm",
        20 => "r8_snorm",
        21 => "rgba32i",
        22 => "rgba16i",
        23 => "rgba8i",
        24 => "r32i",
        25 => "rg32i",
        26 => "rg16i",
        27 => "rg8i",
        28 => "r16i",
        29 => "r8i",
        30 => "rgba32ui",
        31 => "rgba16ui",
        32 => "rgba8ui",
        33 => "r32ui",
        34 => "rgb10_a2ui",
        35 => "rg32ui",
        36 => "rg16ui",
        37 => "rg8ui",
        38 => "r16ui",
        39 => "r8ui",
        40 => "r64ui",
        41 => "r64i",
        _ => return None,
    })
}