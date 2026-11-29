module
public import Mathlib.MeasureTheory.Constructions.BorelSpace.Real
public import Mathlib.MeasureTheory.Measure.MeasureSpaceDef

@[expose] public section
example : MeasurableSpace ℝ := inferInstance
