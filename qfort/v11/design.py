def grid(seeds,mode):
    for seed in seeds:
        for share in (.1,.4,.7,1.):
            for obj in ("ce","weighted_ce","balanced_sampling","global_prior","oracle_sampling","fedlc_style"):
                for method in ("fedavg","fedprox","scaffold"):
                    yield [seed,share,obj,method,0,"clean",0.,"mlp"]
