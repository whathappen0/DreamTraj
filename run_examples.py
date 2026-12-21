#!/usr/bin/env python3
"""Run the example inputs.

    python run_examples.py                       # teapot, knife, round_plate
    python run_examples.py keyboard kettle       # any of the names below
    python run_examples.py all

Models are loaded once.  Results are written to outputs/<name>/; the options of infer.py apply here too.
"""
import argparse
import os

from infer import ROOT, add_model_args, make_job, run

EXAMPLES = {
    "teapot": dict(
        image="examples/move_teapot.jpg", object="small brown ceramic teapot", seed=4,
        instruction="Pick up the teapot on the right with the right hand, simulate pouring tea into the teapot on the left, then put the small teapot back on the right."),
    "knife": dict(
        image="examples/move_knife.jpg", object="purple toy knife with wooden handle", seed=0,
        instruction="Pick up the kitchen knife with the right hand, move it onto the plate so the knife is perpendicular to the plate surface, and make a chopping motion."),
    "round_plate": dict(
        image="examples/move_round_plate.png", object="white round plate", seed=0,
        instruction="Lift the white round plate from the right side of the mat and place it on top of the digital scale."),
    "kitchen_knife": dict(
        image="examples/move_kitchen_knife.jpg", object="black handled knife", seed=4,
        instruction="Pick up the kitchen knife with the right hand, move it onto the black plate so the knife is perpendicular to the plate's surface, and simulate cutting vegetables."),
    "red_toy_car": dict(
        image="examples/move_red_toy_car.jpg", object="red toy car", seed=0,
        instruction="Move the red toy car from the right side of the blue towel to the left side."),
    "kettle": dict(
        image="examples/move_kettle.jpg", object="pink electric kettle", seed=1,
        instruction="Pick up the pink electric kettle, tip it to pour into the blue cup, and put it back down."),
    "plate": dict(
        image="examples/move_plate.png", object="white round plate", seed=1,
        instruction="Place the white plate onto the electronic scale on the right."),
    "keyboard": dict(
        image="examples/real_keyboard.jpg", object="keyboard", seed=99,
        instruction="Take both hands and pick up the keyboard, raise it slightly, and then put it back in its original position. The camera stays completely still throughout."),
    "figurine": dict(
        image="examples/real_figurine.jpg", object="figurine", seed=99,
        instruction="Pick up the figurine from the table and hold it up to inspect it."),
    "bowl": dict(
        image="examples/move_bowl.jpg", object="white ceramic bowl", seed=0,
        instruction="Pick up the white ceramic bowl from the top of the cabinet and put it down into the open drawer below."),
    "spatula": dict(
        image="examples/move_spatula.jpg", object="red plastic spatula", seed=1, letterbox=True,
        instruction="Place the red spatula on the white plate on the left side of the table."),
    "cup_pour": dict(
        image="examples/real_cup_pour.jpg", object="cup", seed=2024,
        instruction="Use your right hand to pick up the cyan cup on the right and simulate the action of pouring water into the bottle on the left."),
}
DEFAULT = ["teapot", "knife", "round_plate"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", default=DEFAULT, metavar="name", help="example names, or 'all'")
    add_model_args(ap)
    a = ap.parse_args()
    names = list(EXAMPLES) if a.names == ["all"] else a.names
    unknown = [n for n in names if n not in EXAMPLES]
    if unknown:
        ap.error(f"unknown example {unknown}; choose from {', '.join(EXAMPLES)}")
    os.chdir(ROOT)
    run([make_job(n, **EXAMPLES[n]) for n in names], a)


if __name__ == "__main__":
    main()
