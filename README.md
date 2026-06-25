# Higher-Order Locomotion

Research code for quadruped locomotion policies that treat the robot as a cell
complex: joints, the couplings between them, and whole limbs as separate objects,
with Hodge-style message passing between them.

```bash
pip install -e ".[sim,dev]"
bash scripts/fetch_robot_models.sh
```
