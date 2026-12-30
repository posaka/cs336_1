import argparse
import torch
import numpy as np
from pathlib import Path

from cs336_basics.transformer import TransformerLM
from cs336_basics.adamw import AdamW
from cs336_basics.function import lr_cosine_schedule, cross_entropy, gradient_clipping
from cs336_basics.training import get_batch, save_checkpoint

dtype_map = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

NUM_VALID_BATCHES = 10


@torch.no_grad()
def compute_valid_loss(model: TransformerLM, val_sample: tuple[torch.Tensor, torch.Tensor]) -> float:
    sequences, targets = val_sample
    batches = zip(sequences.chunk(NUM_VALID_BATCHES), targets.chunk(NUM_VALID_BATCHES))
    total = sum(cross_entropy(model(x), y) * len(x) for x, y in batches)
    return (total / len(sequences)).item()


def main():
    parser = argparse.ArgumentParser()

    # model hyperparameters
    parser.add_argument("--vocab_size", type=int)
    parser.add_argument("--max_seq_len", type=int)
    parser.add_argument("--num_layers", type=int)
    parser.add_argument("--d_model", type=int)
    parser.add_argument("--num_heads", type=int)
    parser.add_argument("--d_ff", type=int)
    parser.add_argument("--theta", type=float)
    parser.add_argument("--device", type=torch.device)
    parser.add_argument("--dtype", type=str)

    # optimizer hyperparameters
    parser.add_argument("--max_learning_rate", type=float)
    parser.add_argument("--min_learning_rate", type=float)
    parser.add_argument("--warmup_iters", type=int)
    parser.add_argument("--cosine_cycle_iters", type=int)
    parser.add_argument("--beta1", type=float)
    parser.add_argument("--beta2", type=float)
    parser.add_argument("--eps", type=float)
    parser.add_argument("--weight_decay", type=float)
    parser.add_argument("--max_l2_norm", type=float)

    # checkpoint path
    parser.add_argument("--checkpoint_path", type=str)

    # training
    parser.add_argument("--max_iterations", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--context_length", type=int)

    # dataset path
    parser.add_argument("--training_dataset_path", type=str)
    parser.add_argument("--validation_dataset_path", type=str)

    # interval
    parser.add_argument("--checkpoint_interval", type=int)
    parser.add_argument("--log_interval", type=int)

    args = parser.parse_args()

    model = TransformerLM(
        vocab_size=args.vocab_size,
        context_length=args.max_seq_len,
        num_layers=args.num_layers,
        d_model=args.d_model,
        num_heads=args.num_heads,
        d_ff=args.d_ff,
        theta=args.theta,
        device=args.device,
        dtype=dtype_map[args.dtype],
    )

    optimizer = AdamW(
        params=model.parameters(),
        lr=0,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay
    )

    training_dataset = np.memmap(args.training_dataset_path, dtype=np.uint16)
    validation_dataset = np.memmap(args.validation_dataset_path, dtype=np.uint16)
    val_sample = get_batch(
        dataset=validation_dataset,
        batch_size=args.batch_size * NUM_VALID_BATCHES,
        context_length=args.context_length,
        device=args.device,
    )

    # Checkpoint path concatenation
    latest_checkpoint_path = Path(args.checkpoint_path) / "latest_checkpoint.pickle"
    best_checkpoint_path = Path(args.checkpoint_path) / "best_checkpoint.pickle"

    best_val_loss = torch.inf
    recent_train_loss_sum = 0
    # core training loop
    for i in range(args.max_iterations):
        # clear grad
        optimizer.zero_grad(set_to_none=True)

        # sample a batch
        sequences, targets = get_batch(
            dataset=training_dataset,
            batch_size=args.batch_size,
            context_length=args.context_length,
            device=args.device,
        )
        # forward propagation
        pred = model(sequences)

        # loss calculation
        loss = cross_entropy(pred, targets)

        # back propagation
        loss.backward()
        gradient_clipping(model.parameters(), max_l2_norm=args.max_l2_norm)

        # parameter update
        new_lr = lr_cosine_schedule(
            it=i,
            max_learning_rate=args.max_learning_rate,
            min_learning_rate=args.min_learning_rate,
            warmup_iters=args.warmup_iters,
            cosine_cycle_iters=args.cosine_cycle_iters
        )

        for group in optimizer.param_groups:
            group["alpha"] = new_lr

        optimizer.step()



        # save a checkpoint
        if (i + 1) % args.checkpoint_interval == 0:
            save_checkpoint(model, optimizer, i + 1, latest_checkpoint_path)

        # print training and validation performance
        recent_train_loss_sum += loss.detach()
        log_step = (i + 1) % args.log_interval == 0
        check_best = (i + 1) % 100 == 0
        if log_step or check_best:
            val_loss = compute_valid_loss(model, val_sample)

        if log_step:
            train_loss = recent_train_loss_sum / args.log_interval
            print(f"iteration: {i + 1}, training_loss: {train_loss}, validation_loss: {val_loss}")
            recent_train_loss_sum = 0

        # early stop
        if check_best:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(model, optimizer, i + 1, best_checkpoint_path)
            if val_loss < 2:
                break

if __name__ == "__main__":
    main()
