# AeroGraph walkthrough

1. Start the stack with `docker compose up --build`. Open [the explorer](http://localhost:8000/explorer).
2. Select **DCA23FA149** and run **Causal paths**. The longest returned path combines the reviewed expectation-bias and decision-error annotations in the NTSB's Austin runway-incursion findings. Select a causal edge to open its source evidence.
3. Run **Related ASRS** for the same case. Open one of the returned ASRS accounts and inspect its NASA report-set citation.
4. Select **DCA24MA063** and run **Revisions**. Compare the Alaska Airlines 1282 preliminary text with the subsequent NTSB findings. Use **Pinned text and offsets** to verify the exact cited wording.
5. Ask `What caused DCA99MA999?` to see an out-of-corpus abstention.
6. Run the [demo notebook](../notebooks/aerograph_demo.ipynb) to inspect the same evidence and graph without Docker. Run `aerograph benchmark --split holdout` to reproduce the release check.
