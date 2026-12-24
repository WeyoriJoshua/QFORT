def grid(seeds,mode):
    for seed in seeds:
        for share in (.1,.4,.7,1.):
            for obj in ("ce","weighted_ce","balanced_sampling","global_prior","oracle_sampling","fedlc_floor","inheritance_control"):
                yield [seed,share,obj,"fedavg",0,"clean",0.,"mlp"]
