# Qualitative HellaSwag cases

(a) the 3 lowest-order examples FP16 gets right but P2-50% gets wrong; (b) the 3 lowest-order examples FP16 gets
    right but Q2-INT3 gets wrong; (c) the 2 lowest-order examples where FP16 is wrong but some compressed model is right;
    (d) the 2 lowest-order examples every configuration gets right.

Scores are length-normalised log-likelihoods (sum over continuation tokens / characters); the predicted ending (acc_norm) is marked *, the gold ending is in bold.

## order 0 — FP16 right, P2 50% wrong

**Context:** Clean and jerk: A lady walks to a barbell. She bends down and grabs the pole. The lady

| ending | fp16 | p1_s50 | p2_s50 | p3_s50 | p2x24_s50 | q1_b3 | q2_b3 | q3_int3 | q3p_int3 |
|---|---|---|---|---|---|---|---|---|---|
| swings and lands in her arms. | -0.985 | -1.072 | -0.839 | -0.836 | -0.921 | -1.032 | -0.892 | -0.793 | -0.917 |
| pulls the barbell forward. | -0.504 | -0.985 | -0.456 | -0.443 | -0.636 | -0.612 | -0.543 | -0.556 | -0.512 |
| pulls a rope attached to the barbell. | -0.469 | -0.807 | -0.386* | -0.419* | -0.583* | -0.643 | -0.462* | -0.442* | -0.475 |
| **stands and lifts the weight over her head.** | -0.350* | -0.776* | -0.516 | -0.508 | -0.729 | -0.498* | -0.481 | -0.482 | -0.455* |

## order 16 — FP16 right, P2 50% wrong

**Context:** Clean and jerk: A man in a blue shirt and shorts lifts a large weight over his head. Another man is filming it. The same man comes back and lifts the weight over his head again. He

| ending | fp16 | p1_s50 | p2_s50 | p3_s50 | p2x24_s50 | q1_b3 | q2_b3 | q3_int3 | q3p_int3 |
|---|---|---|---|---|---|---|---|---|---|
| **drops it on the ground and walks away.** | -0.320* | -0.841 | -0.394 | -0.412 | -0.525 | -0.403 | -0.464 | -0.444 | -0.483 |
| again lifts the weight over his head. | -0.353 | -0.514* | -0.276* | -0.292* | -0.293* | -0.358* | -0.368* | -0.411* | -0.328* |
| drops it and runs towards the camera. | -0.451 | -0.933 | -0.493 | -0.505 | -0.636 | -0.570 | -0.627 | -0.592 | -0.587 |
| drops it onto the floor where it gets stuck. | -0.610 | -1.062 | -0.689 | -0.679 | -0.716 | -0.591 | -0.743 | -0.689 | -0.728 |

## order 20 — FP16 right, P2 50% wrong

**Context:** Clean and jerk: A man is in the gym in tight he bends over picks up a weight over his head and drops it back down. He walks back and loosens up before walking back up and doing it again adding more weight. He

| ending | fp16 | p1_s50 | p2_s50 | p3_s50 | p2x24_s50 | q1_b3 | q2_b3 | q3_int3 | q3p_int3 |
|---|---|---|---|---|---|---|---|---|---|
| finally lifts the weight over his head over his own head. | -0.497 | -0.747 | -0.548 | -0.550 | -0.597 | -0.552 | -0.491 | -0.529 | -0.520 |
| turns his back towards the camera and continues talking to the camera … | -0.560 | -0.729 | -0.543 | -0.567 | -0.685 | -0.495 | -0.523 | -0.547 | -0.547 |
| **does this multiple times adding more and more weight to the rack.** | -0.334* | -0.663* | -0.341 | -0.342 | -0.574 | -0.396* | -0.417* | -0.463 | -0.441 |
| walks back up and drops the weights back down. | -0.346 | -0.691 | -0.334* | -0.323* | -0.440* | -0.415 | -0.458 | -0.441* | -0.366* |

## order 18 — FP16 right, Q2 INT3 wrong

**Context:** Sharpening knives: A woman wearing a tan apron is holding a knife and talking. She then shows an appliance on the table and tilts it upwards. She

| ending | fp16 | p1_s50 | p2_s50 | p3_s50 | p2x24_s50 | q1_b3 | q2_b3 | q3_int3 | q3p_int3 |
|---|---|---|---|---|---|---|---|---|---|
| **turns a dial on the appliance and sets it back down.** | -0.480* | -0.889 | -0.544* | -0.559 | -0.800 | -0.741 | -0.673 | -0.667 | -0.575* |
| continues sliding the blade over the appliance. | -0.532 | -0.799* | -0.568 | -0.538* | -0.669* | -0.639* | -0.619* | -0.629* | -0.631 |
| takes a quarter of an inch of the device and holds it against a piece … | -0.679 | -0.814 | -0.678 | -0.668 | -0.799 | -0.774 | -0.739 | -0.717 | -0.699 |
| removes a lemon from a jar and places it into a pot. | -0.595 | -0.879 | -0.593 | -0.583 | -0.820 | -0.760 | -0.673 | -0.707 | -0.689 |

## order 23 — FP16 right, Q2 INT3 wrong

**Context:** Playing polo: A group of men on donkeys play a form of polo on a dirt field. The

| ending | fp16 | p1_s50 | p2_s50 | p3_s50 | p2x24_s50 | q1_b3 | q2_b3 | q3_int3 | q3p_int3 |
|---|---|---|---|---|---|---|---|---|---|
| **camera pans to people watching the game.** | -0.629* | -1.009 | -0.820* | -0.842* | -1.013 | -0.679* | -0.863 | -0.832 | -0.783 |
| camera follows the pack as they chase a dirt bucker. | -1.094 | -1.482 | -1.103 | -1.090 | -1.131 | -1.193 | -1.222 | -1.215 | -1.123 |
| men fall to the ground. | -0.865 | -1.007* | -0.858 | -0.852 | -0.941 | -0.720 | -0.801* | -0.724* | -0.718* |
| group of players are shown riding horses by goalie during a competitio… | -0.891 | -1.174 | -0.906 | -0.889 | -0.909* | -0.920 | -0.960 | -0.929 | -0.916 |

## order 70 — FP16 right, Q2 INT3 wrong

**Context:** Having an ice cream: A child sitting at restaurant table places his hands in a dessert. The child uses his hands to eat the food. The adult

| ending | fp16 | p1_s50 | p2_s50 | p3_s50 | p2x24_s50 | q1_b3 | q2_b3 | q3_int3 | q3p_int3 |
|---|---|---|---|---|---|---|---|---|---|
| scratches his chin. | -0.921 | -1.202 | -0.839 | -0.872 | -1.176 | -0.892 | -0.750 | -0.877 | -0.782 |
| hands the child something from a purse. | -0.710 | -1.059 | -0.754 | -0.781 | -0.926 | -0.877 | -0.584* | -0.700 | -0.779 |
| takes his hands off of his causing the child to fall over again. | -0.673 | -0.984* | -0.634* | -0.647* | -0.736* | -0.760 | -0.712 | -0.714 | -0.735 |
| **keeps the child from spilling the food on the floor and helps feed him…** | -0.567* | -1.000 | -0.694 | -0.717 | -0.862 | -0.654* | -0.657 | -0.639* | -0.674* |

## order 3 — FP16 wrong, a compressed model right

**Context:** Sharpening knives: He then takes the knife and sharpens it against the wood piece. He then notices a little black and green poisonous frog sitting next to him. The frog

| ending | fp16 | p1_s50 | p2_s50 | p3_s50 | p2x24_s50 | q1_b3 | q2_b3 | q3_int3 | q3p_int3 |
|---|---|---|---|---|---|---|---|---|---|
| eventually gets to get up and marches out of the room waving its body … | -0.806 | -1.248 | -0.867 | -0.846 | -1.006 | -0.986 | -0.948 | -0.915 | -0.948 |
| then starts to get up from the chair and begins walking towards the ca… | -0.563* | -0.856* | -0.629 | -0.609* | -0.792* | -0.688* | -0.618* | -0.638* | -0.584* |
| **then escapes and jumps away.** | -0.657 | -1.167 | -0.622* | -0.636 | -0.839 | -0.956 | -0.715 | -0.711 | -0.655 |
| is acting crazy and attacking him while he is cooking. | -0.713 | -1.019 | -0.681 | -0.704 | -0.808 | -0.738 | -0.801 | -0.855 | -0.764 |

## order 12 — FP16 wrong, a compressed model right

**Context:** Ice fishing: A man dressed in yellow and black winter clothes ice fishes on a a frozen lake. The man

| ending | fp16 | p1_s50 | p2_s50 | p3_s50 | p2x24_s50 | q1_b3 | q2_b3 | q3_int3 | q3p_int3 |
|---|---|---|---|---|---|---|---|---|---|
| **is reeling in a fish for a long time.** | -0.765 | -0.795* | -0.722 | -0.715 | -0.897 | -0.880 | -0.862 | -0.778 | -0.788 |
| spins with his fishing pole in the air. | -0.547* | -0.896 | -0.711* | -0.678* | -0.847* | -0.656* | -0.600* | -0.559* | -0.634* |
| does a trick on his dirty ice fishing line. | -0.892 | -1.057 | -0.975 | -0.947 | -1.031 | -0.862 | -0.960 | -0.892 | -0.878 |
| does numerous tricks as he goes through these beauty course courses of… | -0.877 | -1.144 | -0.949 | -0.935 | -1.077 | -1.018 | -0.973 | -0.951 | -1.029 |

## order 4 — all configurations right

**Context:** Sharpening knives: He then notices a little black and green poisonous frog sitting next to him. The frog then escapes and jumps away. He

| ending | fp16 | p1_s50 | p2_s50 | p3_s50 | p2x24_s50 | q1_b3 | q2_b3 | q3_int3 | q3p_int3 |
|---|---|---|---|---|---|---|---|---|---|
| sits and hugs another man and also adjusts his camera. | -1.011 | -1.237 | -1.047 | -1.030 | -1.067 | -1.384 | -1.151 | -1.114 | -1.071 |
| then sits there staring at his text machine as if he has actually been… | -0.879 | -1.103 | -0.897 | -0.899 | -0.962 | -1.471 | -1.025 | -0.980 | -0.899 |
| **explains how the frog secretes a poisonous fluid that can be extremely…** | -0.559* | -0.849* | -0.522* | -0.518* | -0.724* | -0.970* | -0.694* | -0.655* | -0.665* |
| takes the frog on his hand and tickles the back of it. | -0.732 | -0.891 | -0.779 | -0.739 | -0.838 | -1.179 | -0.814 | -0.757 | -0.814 |

## order 7 — all configurations right

**Context:** Archery: A man in brown jacket is pulling out an arrow from the target board, then he was talking to the camera, then he pull out his bow and started to use it with his bow to hit the target board, he fired his bows several times. The man

| ending | fp16 | p1_s50 | p2_s50 | p3_s50 | p2x24_s50 | q1_b3 | q2_b3 | q3_int3 | q3p_int3 |
|---|---|---|---|---|---|---|---|---|---|
| played paper if and shoot the arrows to hit the target, then he hang f… | -0.815 | -1.032 | -0.760 | -0.748 | -0.839 | -0.859 | -0.876 | -0.836 | -0.820 |
| **went to the target board and talked to the camera.** | -0.382* | -0.591* | -0.362* | -0.364* | -0.337* | -0.457* | -0.433* | -0.411* | -0.354* |
| eventually throw the arrow, but it flew into the gravel is near the ta… | -0.845 | -1.060 | -0.883 | -0.868 | -1.043 | -0.963 | -0.892 | -0.902 | -0.940 |
| have his bow as he talk to the camera, he pulled it out to show how to… | -0.886 | -1.255 | -0.861 | -0.856 | -0.898 | -0.948 | -0.917 | -0.861 | -0.880 |
