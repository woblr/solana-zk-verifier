//! Simple multiplication circuit: a * b = c (public).

use halo2_proofs::{
    circuit::{Layouter, SimpleFloorPlanner, Value},
    plonk::{
        Advice, Circuit, Column, ConstraintSystem,
        Instance, Selector,
    },
    poly::Rotation,
};
use halo2_proofs::halo2curves::bn256::Fr;

#[derive(Clone, Debug)]
pub struct MulConfig {
    pub a:    Column<Advice>,
    pub b:    Column<Advice>,
    pub c:    Column<Advice>,
    pub inst: Column<Instance>,
    pub sel:  Selector,
}

#[derive(Clone, Debug, Default)]
pub struct MulCircuit {
    pub a: Value<Fr>,
    pub b: Value<Fr>,
}

impl Circuit<Fr> for MulCircuit {
    type Config       = MulConfig;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self { Self::default() }

    fn configure(meta: &mut ConstraintSystem<Fr>) -> MulConfig {
        let a    = meta.advice_column();
        let b    = meta.advice_column();
        let c    = meta.advice_column();
        let inst = meta.instance_column();
        let sel  = meta.selector();

        meta.enable_equality(a);
        meta.enable_equality(b);
        meta.enable_equality(c);
        meta.enable_equality(inst);

        meta.create_gate("mul", |cells| {
            let s  = cells.query_selector(sel);
            let qa = cells.query_advice(a, Rotation::cur());
            let qb = cells.query_advice(b, Rotation::cur());
            let qc = cells.query_advice(c, Rotation::cur());
            vec![s * (qa * qb - qc)]
        });

        MulConfig { a, b, c, inst, sel }
    }

    fn synthesize(
        &self,
        config: MulConfig,
        mut layouter: impl Layouter<Fr>,
    ) -> Result<(), halo2_proofs::plonk::ErrorFront> {
        let c_cell = layouter.assign_region(
            || "mul",
            |mut region| {
                config.sel.enable(&mut region, 0)?;
                region.assign_advice(|| "a", config.a, 0, || self.a)?;
                region.assign_advice(|| "b", config.b, 0, || self.b)?;
                region.assign_advice(|| "c", config.c, 0, || self.a * self.b)
            },
        )?;
        layouter.constrain_instance(c_cell.cell(), config.inst, 0)
    }
}