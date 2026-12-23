# The wrong score was compared here

This note was written after the run. The other files in this folder are as the harness wrote them.

The paper's 83.2 is an accuracy. The authors' code prints two scores, `F1Mi` and `F1Ma`. Each node has exactly one label, so `F1Mi`, the micro F1, is the accuracy.
`F1Ma` is the macro F1, which is another score. The scout chose `F1Ma`, the harness did not warn, and the author allowed it. So the verdict in the report compares two different things.

The same two offline runs printed `F1Mi` as well: 83.85 and 84.30, on average 84.08. That is 0.88 higher than claimed, and up to 1.0 is allowed. The right score would have given the same verdict.
