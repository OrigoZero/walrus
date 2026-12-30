//! Function bodies held as the bytes they were parsed from.
//!
//! A module parsed with `ModuleConfig::keep_function_bodies` reads each body
//! once, records where it names another item of the module, and holds the rest
//! as bytes: an emit copies them, writing each item's new index in its place.
//! `Module::read_function_body` turns one body into the instruction IR, for a
//! pass that reads or edits its instructions.

use crate::emit::IdsToIndices;
use crate::error::Result;
use crate::ir::{dfs_pre_order_mut, Instr, InstrLocId, InstrSeq, VisitorMut};
use crate::parse::IndicesToIds;
use crate::{
    DataId, ElementId, FunctionId, GlobalId, LocalFunction, MemoryId, TableId, TagId, TypeId,
};
use std::collections::HashMap;
use std::ops::Range;
use wasmparser::{BinaryReader, FunctionBody, ValidatorResources, WasmFeatures};

/// The input every kept body of a module is a range of, and what turning one
/// into the IR reads.
#[derive(Debug)]
pub(crate) struct KeptSource {
    /// The input's bytes from the first function body to the last one's end.
    pub bytes: Vec<u8>,
    /// Where `bytes` starts in the input.
    pub offset: usize,
    pub features: WasmFeatures,
    pub resources: ValidatorResources,
    /// The input's indices, whose locals are those of the bodies read so far.
    pub indices: IndicesToIds,
}

impl KeptSource {
    pub(crate) fn body(&self, body: &KeptBody) -> FunctionBody<'_> {
        FunctionBody::new(BinaryReader::new_features(
            &self.bytes[body.range.clone()],
            self.offset + body.range.start,
            self.features,
        ))
    }
}

/// An item a kept body names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyItem {
    /// A `call`, a `return_call` or a `ref.func`.
    Func(FunctionId),
    /// The type of an indirect call.
    Type(TypeId),
    /// The type of a block.
    BlockType(TypeId),
    /// A global.
    Global(GlobalId),
    /// A table.
    Table(TableId),
    /// A data segment.
    Data(DataId),
    /// An element segment.
    Element(ElementId),
    /// An exception tag.
    Tag(TagId),
}

#[derive(Debug)]
struct Operand {
    /// Where the operand is, from the body's start.
    at: u32,
    /// How many bytes it takes in the input.
    len: u8,
    /// Whether it is the operand of a `ref.func`.
    ref_func: bool,
    item: BodyItem,
}

/// A function body held as its bytes and the items they name.
#[derive(Debug)]
pub struct KeptBody {
    /// The body, locals and all, in `KeptSource::bytes`.
    range: Range<usize>,
    /// The function's index in the input, and its type's.
    pub(crate) index: u32,
    pub(crate) type_index: u32,
    operands: Vec<Operand>,
    instructions: u64,
    memory: Option<MemoryId>,
    grows_memory: bool,
    reads_atomically: bool,
    catches: bool,
}

impl KeptBody {
    /// Every item the body names, one entry for each place that names it.
    pub fn items(&self) -> impl Iterator<Item = BodyItem> + '_ {
        self.operands.iter().map(|operand| operand.item)
    }

    /// The functions the body names, each open to being replaced by another
    /// of the same type.
    pub fn functions_mut(&mut self) -> impl Iterator<Item = &mut FunctionId> {
        self.operands
            .iter_mut()
            .filter_map(|operand| match &mut operand.item {
                BodyItem::Func(func) => Some(func),
                _ => None,
            })
    }

    /// The functions the body calls.
    pub fn calls(&self) -> impl Iterator<Item = FunctionId> + '_ {
        self.operands
            .iter()
            .filter_map(|operand| match operand.item {
                BodyItem::Func(func) if !operand.ref_func => Some(func),
                _ => None,
            })
    }

    /// The functions the body calls, each open to being replaced by another of
    /// the same type.
    pub fn calls_mut(&mut self) -> impl Iterator<Item = &mut FunctionId> {
        self.operands
            .iter_mut()
            .filter_map(|operand| match &mut operand.item {
                BodyItem::Func(func) if !operand.ref_func => Some(func),
                _ => None,
            })
    }

    /// The functions a `ref.func` of the body names.
    pub(crate) fn ref_funcs(&self) -> impl Iterator<Item = FunctionId> + '_ {
        self.operands
            .iter()
            .filter_map(|operand| match operand.item {
                BodyItem::Func(func) if operand.ref_func => Some(func),
                _ => None,
            })
    }

    /// The memory the body reads, writes, sizes or grows.
    pub fn memory(&self) -> Option<MemoryId> {
        self.memory
    }

    /// Whether the body holds a `memory.grow`.
    pub fn grows_memory(&self) -> bool {
        self.grows_memory
    }

    /// Whether the body holds an atomic instruction that reads: a load, a
    /// read-modify-write, a compare-and-exchange, a wait or a fence.
    pub fn reads_atomically(&self) -> bool {
        self.reads_atomically
    }

    /// Whether the body holds a `try_table`.
    pub fn catches(&self) -> bool {
        self.catches
    }

    /// The number of instructions in the body.
    pub(crate) fn size(&self) -> u64 {
        self.instructions
    }

    /// Name in `func`, which this body was read into, the functions this body
    /// names in place of the input's.
    pub(crate) fn follow_replaced_functions(
        &self,
        func: &mut LocalFunction,
        indices: &IndicesToIds,
        source: &KeptSource,
    ) -> Result<()> {
        let bytes = &source.bytes[self.range.clone()];
        let mut replaced = HashMap::new();
        for operand in &self.operands {
            let BodyItem::Func(now) = operand.item else {
                continue;
            };
            let at = operand.at as usize;
            let read = leb128::read::unsigned(&mut &bytes[at..])?;
            if indices.get_func(read as u32)? != now {
                // Each instruction that names a function is one byte of opcode
                // and then the function.
                let instruction = source.offset + self.range.start + at - 1;
                replaced.insert(InstrLocId::new(instruction as u32), now);
            }
        }
        if replaced.is_empty() {
            return Ok(());
        }
        struct Follow(HashMap<InstrLocId, FunctionId>);
        impl VisitorMut for Follow {
            fn start_instr_seq_mut(&mut self, seq: &mut InstrSeq) {
                for (instr, at) in &mut seq.instrs {
                    let Some(now) = self.0.get(at) else {
                        continue;
                    };
                    match instr {
                        Instr::Call(call) => call.func = *now,
                        Instr::ReturnCall(call) => call.func = *now,
                        Instr::RefFunc(reference) => reference.func = *now,
                        _ => unreachable!("the instruction names a function"),
                    }
                }
            }
        }
        let entry = func.entry_block();
        dfs_pre_order_mut(&mut Follow(replaced), func, entry);
        Ok(())
    }

    /// The body with each item at the index `indices` gives it.
    pub(crate) fn emit(&self, source: &KeptSource, indices: &IdsToIndices) -> Vec<u8> {
        let bytes = &source.bytes[self.range.clone()];
        let mut out = Vec::with_capacity(bytes.len());
        let mut copied = 0;
        for operand in &self.operands {
            let at = operand.at as usize;
            out.extend_from_slice(&bytes[copied..at]);
            copied = at + usize::from(operand.len);
            let index = match operand.item {
                BodyItem::Func(id) => indices.get_func_index(id),
                BodyItem::Type(id) => indices.get_type_index(id),
                BodyItem::BlockType(id) => {
                    let index = i64::from(indices.get_type_index(id));
                    leb128::write::signed(&mut out, index).expect("a Vec takes every write");
                    continue;
                }
                BodyItem::Global(id) => indices.get_global_index(id),
                BodyItem::Table(id) => indices.get_table_index(id),
                BodyItem::Data(id) => indices.get_data_index(id),
                BodyItem::Element(id) => indices.get_element_index(id),
                BodyItem::Tag(id) => indices.get_tag_index(id),
            };
            leb128::write::unsigned(&mut out, u64::from(index)).expect("a Vec takes every write");
        }
        out.extend_from_slice(&bytes[copied..]);
        out
    }

    /// Read `body`, function `index` of the input, whose bytes are `bytes` and
    /// start at `offset` of it.
    ///
    /// Answers `None` for a body that holds an instruction whose operands are
    /// read through the IR alone: a `try` of the legacy exception handling, a
    /// typed `select`, a reference to a type, or a memory past the first.
    pub(crate) fn read(
        body: &FunctionBody<'_>,
        (index, type_index): (u32, u32),
        offset: usize,
        indices: &IndicesToIds,
    ) -> Result<Option<KeptBody>> {
        let input = body.range();
        let mut kept = KeptBody {
            range: input.start - offset..input.end - offset,
            index,
            type_index,
            operands: Vec::new(),
            instructions: 0,
            memory: None,
            grows_memory: false,
            reads_atomically: false,
            catches: false,
        };
        let mut locals = body.get_locals_reader()?;
        for _ in 0..locals.get_count() {
            if let (_, wasmparser::ValType::Ref(ty)) = locals.read()? {
                use wasmparser::RefType;
                if ![RefType::EXTERNREF, RefType::FUNCREF, RefType::EXNREF].contains(&ty) {
                    return Ok(None);
                }
            }
        }
        let bytes = body.as_bytes();
        let mut ops = body.get_operators_reader()?;
        while !ops.eof() {
            let at = ops.original_position() - input.start;
            ops.read()?;
            let end = ops.original_position() - input.start;
            let mut operands = Operands {
                bytes: &bytes[..end],
                at,
                kept: &mut kept,
                indices,
            };
            if operands.read()?.is_none() {
                return Ok(None);
            }
        }
        ops.finish()?;
        kept.operands.shrink_to_fit();
        Ok(Some(kept))
    }
}

/// The operands of one instruction, read from its opcode on.
struct Operands<'a> {
    bytes: &'a [u8],
    at: usize,
    kept: &'a mut KeptBody,
    indices: &'a IndicesToIds,
}

/// `None` for an instruction a kept body does not hold.
type Holds = Option<()>;

impl Operands<'_> {
    fn byte(&mut self) -> u8 {
        let byte = self.bytes[self.at];
        self.at += 1;
        byte
    }

    /// The next LEB128 number, which the operator reader has read whole.
    fn number(&mut self) -> (u32, Range<usize>) {
        let start = self.at;
        let mut value = 0u64;
        let mut shift = 0;
        loop {
            let byte = self.byte();
            value |= u64::from(byte & 0x7f) << shift;
            shift += 7;
            if byte & 0x80 == 0 {
                return (value as u32, start..self.at);
            }
        }
    }

    fn item(
        &mut self,
        ref_func: bool,
        item: impl FnOnce(&IndicesToIds, u32) -> Result<BodyItem>,
    ) -> Result<Holds> {
        let (index, place) = self.number();
        self.kept.operands.push(Operand {
            at: u32::try_from(place.start)?,
            len: place.len() as u8,
            ref_func,
            item: item(self.indices, index)?,
        });
        Ok(Some(()))
    }

    fn func(&mut self, ref_func: bool) -> Result<Holds> {
        self.item(ref_func, |ids, at| Ok(BodyItem::Func(ids.get_func(at)?)))
    }

    fn table(&mut self) -> Result<Holds> {
        self.item(false, |ids, at| Ok(BodyItem::Table(ids.get_table(at)?)))
    }

    fn element(&mut self) -> Result<Holds> {
        self.item(false, |ids, at| Ok(BodyItem::Element(ids.get_element(at)?)))
    }

    fn data(&mut self) -> Result<Holds> {
        self.item(false, |ids, at| Ok(BodyItem::Data(ids.get_data(at)?)))
    }

    fn tag(&mut self) -> Result<Holds> {
        self.item(false, |ids, at| Ok(BodyItem::Tag(ids.get_tag(at)?)))
    }

    /// The type of a block: a value type or nothing in one byte from 0x40 to
    /// 0x7f, or the index of a function type.
    fn block_type(&mut self) -> Result<Holds> {
        match self.bytes[self.at] {
            0x40 | 0x69 | 0x6f | 0x70 | 0x7b..=0x7f => {
                self.at += 1;
                Ok(Some(()))
            }
            0x41..=0x7a => Ok(None),
            _ => self.item(false, |ids, at| Ok(BodyItem::BlockType(ids.get_type(at)?))),
        }
    }

    /// A `try_table`: its type, and for each of its catches the tag it takes,
    /// when it takes one, and the label it goes to.
    fn try_table(&mut self) -> Result<Holds> {
        self.kept.catches = true;
        if self.block_type()?.is_none() {
            return Ok(None);
        }
        for _ in 0..self.number().0 {
            match self.byte() {
                // catch, catch_ref
                0x00 | 0x01 => self.tag()?,
                // catch_all, catch_all_ref
                0x02 | 0x03 => Some(()),
                _ => return Ok(None),
            };
            self.number();
        }
        Ok(Some(()))
    }

    /// A memory's index, held when it is the first memory's.
    fn memory(&mut self) -> Result<Holds> {
        if self.number().0 != 0 {
            return Ok(None);
        }
        self.kept.memory = Some(self.indices.get_memory(0)?);
        Ok(Some(()))
    }

    /// An access's alignment and offset. Bit 6 of the alignment states that a
    /// memory's index follows it.
    fn access(&mut self) -> Result<Holds> {
        if self.number().0 & 0x40 != 0 {
            return Ok(None);
        }
        self.kept.memory = Some(self.indices.get_memory(0)?);
        Ok(Some(()))
    }

    fn read(&mut self) -> Result<Holds> {
        let opcode = self.byte();
        // `else` and `end` close a sequence and are no instruction of one.
        if !matches!(opcode, 0x05 | 0x0b) {
            self.kept.instructions += 1;
        }
        Ok(match opcode {
            // unreachable, nop, else, throw_ref, end, br, br_if, br_table,
            // return, drop, select, local.*, constants, numerics and
            // ref.is_null.
            0x00 | 0x01 | 0x05 | 0x0a..=0x0f | 0x1a | 0x1b | 0x20..=0x22 | 0x41..=0xc4 | 0xd1 => {
                Some(())
            }
            // block, loop, if
            0x02..=0x04 => self.block_type()?,
            // throw
            0x08 => self.tag()?,
            0x1f => self.try_table()?,
            // call, return_call
            0x10 | 0x12 => self.func(false)?,
            // call_indirect, return_call_indirect
            0x11 | 0x13 => {
                self.item(false, |ids, at| Ok(BodyItem::Type(ids.get_type(at)?)))?;
                self.table()?
            }
            // global.get, global.set
            0x23 | 0x24 => self.item(false, |ids, at| Ok(BodyItem::Global(ids.get_global(at)?)))?,
            // table.get, table.set
            0x25 | 0x26 => self.table()?,
            // Loads and stores.
            0x28..=0x3e => self.access()?,
            // memory.size
            0x3f => self.memory()?,
            // memory.grow
            0x40 => {
                self.kept.grows_memory = true;
                self.memory()?
            }
            // ref.null of an exception, an external reference or a function
            0xd0 => matches!(self.byte(), 0x69 | 0x6f | 0x70).then_some(()),
            // ref.func
            0xd2 => self.func(true)?,
            0xfc => self.bulk()?,
            // The vector instructions that read or write memory are the first
            // twelve and the ones that take a lane.
            0xfd => match self.number().0 {
                0..=11 | 84..=93 => self.access()?,
                _ => Some(()),
            },
            0xfe => self.atomic()?,
            _ => None,
        })
    }

    fn bulk(&mut self) -> Result<Holds> {
        Ok(match self.number().0 {
            // Saturating conversions and wide arithmetic.
            0..=7 | 19..=22 => Some(()),
            // memory.init
            8 => {
                self.data()?;
                self.memory()?
            }
            // data.drop
            9 => self.data()?,
            // memory.copy
            10 => match self.memory()? {
                Some(()) => self.memory()?,
                None => None,
            },
            // memory.fill
            11 => self.memory()?,
            // table.init
            12 => {
                self.element()?;
                self.table()?
            }
            // elem.drop
            13 => self.element()?,
            // table.copy
            14 => {
                self.table()?;
                self.table()?
            }
            // table.grow, table.size, table.fill
            15..=17 => self.table()?,
            _ => None,
        })
    }

    fn atomic(&mut self) -> Result<Holds> {
        Ok(match self.number().0 {
            // memory.atomic.notify, and the atomic stores
            0x00 | 0x17..=0x1d => self.access()?,
            // The waits, the atomic loads, and what reads and writes at once
            0x01 | 0x02 | 0x10..=0x16 | 0x1e..=0x4e => {
                self.kept.reads_atomically = true;
                self.access()?
            }
            // atomic.fence
            0x03 => {
                self.kept.reads_atomically = true;
                Some(())
            }
            _ => None,
        })
    }
}
