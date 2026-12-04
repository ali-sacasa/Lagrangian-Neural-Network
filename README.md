# Lagrangian Neural Networks in JAX

**Juan Manuel Bonilla Arce · Sebastián Alí Sacasa Céspedes** — Escuela de Física, Universidad de Costa Rica

A **Lagrangian neural network** learns a scalar Lagrangian $L_\theta(q, \dot q)$ from trajectories, and the dynamics follows from the Euler–Lagrange equations computed by automatic differentiation. No equations of motion are imposed. Because the model is a variational principle rather than a black-box vector field, it inherits the structure of the physics, including conservation of the energy $J(q, v) = v \cdot \partial L / \partial v - L$.

<p align="center"><img src="output.png" width="420" alt="Training and validation loss"> <img src="output2.png" width="420" alt="Learned versus true trajectory, and conserved energy"></p>

## Mathematics

Given $L_\theta : D \subseteq \mathbb{R}^n \times \mathbb{R}^n \to \mathbb{R}$, the Euler–Lagrange equations

$$
\frac{d}{dt}\frac{\partial L_\theta}{\partial \dot q} - \frac{\partial L_\theta}{\partial q} = 0
$$

can be solved for the acceleration whenever the Hessian $\partial^2 L_\theta / \partial \dot q^2$ is invertible:

$$
\ddot q = \Big(\nabla_{\dot q}\nabla_{\dot q}^\top L_\theta\Big)^{-1}\Big(\nabla_q L_\theta - \big(\nabla_q \nabla_{\dot q}^\top L_\theta\big)\dot q\Big).
$$

The network is trained on the vector field this formula induces. A softplus MLP guarantees the $C^2$ regularity the formula needs.

**Test systems.**

1. A charged particle in 2D under constant $E$ and $B$ fields (Lorentz force). The Lagrangian is velocity-dependent through the vector potential, which is a stringent test.
2. The double pendulum.

**Data.** Trajectories come from an Euler–Maruyama integration of a Langevin SDE with friction. Regularity filters on the conserved energy $J$ and on $\lVert dL \rVert$ ensure smooth initial conditions.

## Notebooks

| Notebook | Content |
|---|---|
| [`Red-Neuronal-Lagrangiana/ProyectoRNL.ipynb`](Red-Neuronal-Lagrangiana/ProyectoRNL.ipynb) | Main project: target Lagrangian, Euler–Lagrange integrator, SDE data generation, the network $L_\theta$, training with optax (Adam + gradient clipping), and diagnostics (loss curves, true vs learned trajectories, energy conservation) |
| [`Red-Neuronal-Lagrangiana/Red_Neuronal_Lagragiana_JuanManuel&SebastiánAlí.ipynb`](Red-Neuronal-Lagrangiana/) | Earlier working version |

The notebooks are in Spanish.

```bash
pip install -U jax jaxlib optax numpy matplotlib
jupyter notebook Red-Neuronal-Lagrangiana/ProyectoRNL.ipynb
```

For GPU or TPU, see the [JAX installation guide](https://github.com/jax-ml/jax#installation).

## Continuation

The follow-up project moves from configuration space to phase space with **dissipative Hamiltonian neural networks** and uses them as generators for Hamiltonian Monte Carlo: [Dissipative-HNN-Hamiltonian-Monte-Carlo](https://github.com/ali-sacasa/Dissipative-HNN-Hamiltonian-Monte-Carlo).

## Citation

```bibtex
@misc{bonilla_sacasa_2026_lnn,
  author       = {Bonilla Arce, Juan Manuel and Sacasa C{\'e}spedes, Sebasti{\'a}n Al{\'i}},
  title        = {Redes Neuronales Lagrangianas: implementaci{\'o}n en JAX con generaci{\'o}n de datos v{\'i}a SDE de Langevin},
  year         = {2026},
  institution  = {Escuela de F{\'i}sica, Universidad de Costa Rica},
  howpublished = {\url{https://github.com/ali-sacasa/Lagrangian-Neural-Network}}
}
```

Please also cite the original LNN paper.

## References

- M. Cranmer, S. Greydanus, S. Hoyer, P. Battaglia, D. Spergel, S. Ho, *Lagrangian Neural Networks*, [arXiv:2003.04630](https://arxiv.org/abs/2003.04630) (2020).
- S. Greydanus, M. Dzamba, J. Yosinski, *Hamiltonian Neural Networks*, NeurIPS (2019).
- P. Mann, *Lagrangian and Hamiltonian Dynamics*, Oxford University Press (2018).

The full reference list is at the end of the main notebook.

---

## License and citation

© 2026 Juan Manuel Bonilla Arce and Sebastián Alí Sacasa Céspedes. **Free for research, teaching and personal use. Commercial use requires a licence.**

| What | Licence |
|---|---|
| Source code | [PolyForm Noncommercial 1.0.0](LICENSE) |
| README, figures and the text of the notebooks | [CC BY-NC-ND 4.0](LICENSE-DOCS) |

You may read, run, share and cite this work for any non-commercial purpose, with attribution. Any commercial use needs a separate licence from the author(s), including use inside a company product or service, paid consulting, or redistribution of the written material. See [COMMERCIAL.md](COMMERCIAL.md); enquiries to sebastian.sacasa@ucr.ac.cr.

To cite it, use GitHub's **"Cite this repository"** button, which reads [`CITATION.cff`](CITATION.cff).
