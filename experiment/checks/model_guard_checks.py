"""Compare mask-based model size with mbi's junction-tree construction."""
import numpy as np
from mbi import Domain as MbiDomain
from mbi.junction_tree import hypothetical_model_size
from experiment.mechanism.data import Domain
from experiment.mechanism.model_guard import ModelGuard


def main():
    rng=np.random.default_rng(6)
    for dimensions in (4,14,22):
        domain=Domain('check',tuple(f'a{i}' for i in range(dimensions)),
                      tuple(int(v) for v in rng.integers(2,15,dimensions)))
        reference_domain=MbiDomain(domain.names,domain.sizes)
        guard=ModelGuard(domain)
        candidates=domain.two_way()+domain.three_way()
        for repeat in range(100):
            chosen=[candidates[int(i)] for i in rng.choice(len(candidates),size=min(10,len(candidates)),replace=False)]
            cliques=domain.one_way()+chosen[:repeat%11]
            expected=hypothetical_model_size(reference_domain,cliques)
            actual=guard.size(cliques)
            np.testing.assert_allclose(actual,expected,rtol=0,atol=0)
        print(dimensions,'attributes: 100 exact model-size comparisons passed',flush=True)


if __name__=='__main__':main()
