//! Function bodies held as their bytes (`ModuleConfig::keep_function_bodies`)
//! make the module the instruction IR makes.

use std::path::{Path, PathBuf};
use walrus::ir::{dfs_in_order, Call, Visitor};
use walrus::{ExportItem, FunctionId, FunctionKind, Module, ModuleConfig};

fn parse(wasm: &[u8], keep: bool) -> Module {
    ModuleConfig::new()
        .generate_producers_section(false)
        .keep_function_bodies(keep)
        .parse(wasm)
        .unwrap()
}

/// The module emitted after a garbage collection.
fn emitted(mut module: Module) -> Vec<u8> {
    walrus::passes::gc::run(&mut module);
    module.emit_wasm()
}

/// The module after the IR read and wrote it until it no longer changed: the
/// form two modules of the same instructions share.
fn settled(wasm: &[u8]) -> String {
    let mut wasm = emitted(parse(wasm, false));
    for _ in 0..4 {
        let next = emitted(parse(&wasm, false));
        if next == wasm {
            break;
        }
        wasm = next;
    }
    wasmprinter::print_bytes(&wasm).unwrap()
}

fn fixtures() -> Vec<PathBuf> {
    let mut found = Vec::new();
    for dir in ["round_trip", "valid", "ir", "function_imports"] {
        for entry in std::fs::read_dir(Path::new("tests").join(dir)).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_some_and(|e| e == "wat") {
                found.push(path);
            }
        }
    }
    found.sort();
    assert!(found.len() > 100, "{} fixtures", found.len());
    found
}

#[test]
fn a_module_of_kept_bodies_is_the_module_the_ir_makes() {
    for path in fixtures() {
        let Ok(wasm) = wat::parse_file(&path) else {
            continue;
        };
        let kept = emitted(parse(&wasm, true));
        assert_eq!(settled(&kept), settled(&wasm), "{}", path.display());

        // Read into instructions one by one, the bodies are the IR's own.
        let mut read = parse(&wasm, true);
        let ids: Vec<_> = read.funcs.iter_local().map(|(id, _)| id).collect();
        for id in ids {
            read.read_function_body(id).unwrap();
        }
        assert!(read
            .funcs
            .iter_local()
            .all(|(_, f)| f.kept_body().is_none()));
        assert_eq!(
            settled(&emitted(read)),
            settled(&wasm),
            "{}",
            path.display()
        );
    }
}

const CALLS: &str = r#"
(module
  (import "env" "unused" (func $unused))
  (import "env" "old" (func $old (param i32)))
  (import "env" "new" (func $new (param i32)))
  (import "env" "tag" (tag $tag (param i32)))
  (memory (export "memory") 1)
  (table $t (export "table") 1 funcref)
  (elem declare func $caller)
  (type $pair (func (result i32 exnref)))
  (func $caller (export "caller") (param i32)
    (local exnref)
    (block $all (result exnref)
      (block $caught (type $pair)
        (try_table (catch_ref $tag $caught) (catch_all_ref $all)
          (call $old (local.get 0)))
        (return))
      (local.set 1)
      (drop)
      (local.get 1))
    (throw_ref))
  (func (export "throws") (throw $tag (i32.const 7)))
  (func (export "names") (result funcref) (ref.func $caller))
  (func $dropped (call $unused)))
"#;

fn exported(module: &Module, name: &str) -> FunctionId {
    let export = module.exports.iter().find(|e| e.name == name).unwrap();
    match export.item {
        ExportItem::Function(id) => id,
        _ => panic!("{name} is a function"),
    }
}

fn calls(module: &Module, id: FunctionId) -> Vec<FunctionId> {
    struct Calls(Vec<FunctionId>);
    impl Visitor<'_> for Calls {
        fn visit_call(&mut self, call: &Call) {
            self.0.push(call.func);
        }
    }
    let FunctionKind::Local(func) = &module.funcs.get(id).kind else {
        panic!("a local function");
    };
    let mut calls = Calls(Vec::new());
    dfs_in_order(&mut calls, func, func.entry_block());
    calls.0
}

#[test]
fn exception_handling_stays_as_bytes() {
    let module = parse(&wat::parse_str(CALLS).unwrap(), true);
    for (id, func) in module.funcs.iter_local() {
        let body = func.kept_body();
        let body = body.unwrap_or_else(|| panic!("{:?} is kept", module.funcs.get(id).name));
        assert_eq!(body.catches(), id == exported(&module, "caller"));
    }
}

#[test]
fn a_function_replaced_in_a_kept_body_is_the_one_it_calls() {
    let wasm = wat::parse_str(CALLS).unwrap();
    let mut kept = parse(&wasm, true);
    let import = |module: &Module, name| module.imports.get_func("env", name).unwrap();
    let (old, new) = (import(&kept, "old"), import(&kept, "new"));
    let caller = exported(&kept, "caller");
    let FunctionKind::Local(func) = &mut kept.funcs.get_mut(caller).kind else {
        panic!("a local function");
    };
    for called in func.kept_body_mut().unwrap().functions_mut() {
        assert_eq!(*called, old);
        *called = new;
    }

    // As bytes: the unused import is gone, so every index moved.
    let wat = wasmprinter::print_bytes(kept.emit_wasm()).unwrap();
    assert!(
        wat.contains("call $new") && !wat.contains("call $old"),
        "{wat}"
    );

    // Read into instructions, the body calls the replacement too.
    kept.read_function_body(caller).unwrap();
    assert_eq!(calls(&kept, caller), [new]);
    walrus::passes::gc::run(&mut kept);
    assert!(kept.imports.find("env", "old").is_none());
    assert!(kept.imports.find("env", "unused").is_none());
    let wat = wasmprinter::print_bytes(kept.emit_wasm()).unwrap();
    assert!(
        wat.contains("call $new") && wat.contains("throw $tag"),
        "{wat}"
    );
}
