"""Exact greedy junction-tree size using small integer graph masks."""
from functools import cache


class ModelGuard:
    def __init__(self, domain):
        self.domain = domain
        self.index = {name:i for i,name in enumerate(domain.names)}
        self.full = (1 << len(domain.names)) - 1

    @cache
    def cells(self, mask):
        count = 1
        while mask:
            bit = mask & -mask
            count *= self.domain.sizes[bit.bit_length()-1]
            mask ^= bit
        return count

    def size(self, cliques):
        adjacency = [0] * len(self.domain.names)
        for clique in cliques:
            mask = sum(1 << self.index[name] for name in clique)
            for name in clique:
                i = self.index[name]
                adjacency[i] |= mask ^ (1 << i)
        remaining = self.full
        bags = []
        while remaining:
            nodes = [i for i in range(len(adjacency)) if remaining & (1 << i)]
            node = min(nodes, key=lambda i:self.cells((adjacency[i] & remaining) | (1 << i)))
            neighbors = adjacency[node] & remaining
            bags.append(neighbors | (1 << node))
            for i in nodes:
                if neighbors & (1 << i):
                    adjacency[i] |= neighbors ^ (1 << i)
            remaining ^= 1 << node
        unique = set(bags)
        maximal = [bag for bag in unique if not any(bag!=other and bag & other == bag for other in unique)]
        return sum(self.cells(bag) for bag in maximal) * 8 / 2**20
