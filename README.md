# Ontological Hilbert Framework (OHF)

Implementação de referência em Python da arquitetura formal OHF para sistemas multiagentes com decomposição:

\[
\mathcal{H}_i = \mathcal{H}_{i\perp} \oplus \mathcal{H}_{i\sim}
\]

- **Camada pública** (`H_perp`): auditável e invariante sob governança.
- **Camada privada** (`H_sim`): coordenada por operadores acoplados \(\Phi_{ij}\).

## Instalação

```bash
pip install -e .
```

## Interfaces principais

### `OHFSubspace(dim_perp, dim_sim)`
Representa o estado de um agente no espaço total.

- `get_perp()` → vetor público com os primeiros `dim_perp` componentes.
- `get_sim()` → vetor privado (`H_sim`).
- `update_sim(new_sim)` → atualiza apenas `H_sim`, preservando a norma privada.

### `OHFGovernance(num_agents, dim_sim)`
Implementa governança fractal \(\Phi_{gov}\):

- Matriz de governança `G` com pesos em razão áurea inversa para conexões com o fundador.
- Operadores complexos `Phi[(i, j)]` inicializados com norma de operador `<= 1` via clipping SVD.
- `apply_gov(agents)` aplica acoplamento apenas em `H_sim` (invariância pública por construção).

### `algorithm1_sgd(phi_dict, loss_fn, eta, max_norm=1.0, steps=100)`
Algoritmo 1 (SGD + projeção proximal por SVD clip), garantindo \(\|\Phi_{ij}\| \leq \text{max_norm}\).

## Exemplo rápido

```bash
python examples/consensus_3agents.py
```

Saída esperada:
- energia pública inicial/final idênticas (invariância da camada pública);
- norma média dos operadores `Phi_ij` limitada por construção.

## Estrutura

- `ohf/core.py`: `OHFSubspace` e `OHFGovernance`
- `ohf/algorithms.py`: `algorithm1_sgd`
- `examples/consensus_3agents.py`: protótipo 3 agentes
- `examples/pettingzoo_skeleton.py`: esqueleto de integração com PettingZoo
- `tests/`: testes de invariância e bounds
