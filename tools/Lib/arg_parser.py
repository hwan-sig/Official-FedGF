import argparse
MODELS = ['FedSAMcnn', 'resnet18_nonorm']

def get_parser():
    parser = argparse.ArgumentParser(description="Standalone training")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--model", type=str, required=True, choices=MODELS)
    parser.add_argument("--pre_trained", action='store_true')
    parser.add_argument("--alg", type=str, required=True)
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--eval_every", type=int, required=True)
    parser.add_argument("--avg_test", action='store_true')
    parser.add_argument("--save_model", action='store_true')
    parser.add_argument("--flatness_every", type=int, default=500,
                        help="FedGF flatness measurement interval; 0 disables it")
    parser.add_argument("--flatness_steps", type=int, default=1,
                        help="Sharpness ascent steps; defaults to one SAM perturbation")
    parser.add_argument("--flatness_rho", type=float, default=None,
                        help="L2 measurement radius; defaults to --rho")

    # dataset distribution
    parser.add_argument("--balance", action='store_true')
    parser.add_argument("--partition", type=str)
    parser.add_argument("--dir_alpha", type=str)
    parser.add_argument("--transform", action='store_true')

    parser.add_argument("--wandb_project_name", type=str, required=True)

    parser.add_argument("--total_client", type=int, default=100)
    parser.add_argument("--com_round", type=int)

    parser.add_argument("--sample_ratio", type=float)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight_decay", type=float, default=0.0004)
    parser.add_argument("--momentum", type=float, default=0)

    # scaffold
    parser.add_argument("--g_lr", type=float)
    # feddyn
    parser.add_argument("--alpha", type=float)
    # fedprox
    parser.add_argument("--mu", type=float)
    # fedsam
    parser.add_argument("--rho", type=float)
    # fedasam
    parser.add_argument("--eta", type=float)
    # mofedsam, fedavgm
    parser.add_argument("--beta", type=float)
    parser.add_argument("--eta_g", type=float, default=1)
    # FedGF
    parser.add_argument("--T_D", type=float)
    parser.add_argument("--g_rho", type=float)
    parser.add_argument("--W", type=int)

    args = parser.parse_args()
    if args.flatness_every < 0:
        parser.error("--flatness_every must be nonnegative")
    if args.flatness_steps < 1:
        parser.error("--flatness_steps must be positive")
    if args.flatness_rho is not None and args.flatness_rho < 0:
        parser.error("--flatness_rho must be nonnegative")
    if args.flatness_rho is None:
        args.flatness_rho = args.rho
    if args.alg == "fedgf" and args.flatness_every and (
            args.flatness_rho is None or args.flatness_rho < 0):
        parser.error("Flatness measurement requires a nonnegative --rho or --flatness_rho")
    return args
