# Chapter 33 — Object detection and segmentation

Course website: [https://gokaran-shukla.github.io/pytorch-course/](https://gokaran-shukla.github.io/pytorch-course/)

!!! abstract "Learning outcomes"
    1. Compute the overlap (IoU) of boxes with broadcasting, and remove duplicates with non-maximum suppression.
    2. Turn "where is it?" into a regression problem with grid cells, offsets and log sizes.
    3. Train a small detector from scratch, with a focal loss for the rare centres.
    4. Compute average precision correctly, and explain why it falls with a stricter overlap.
    5. Explain set prediction with the Hungarian algorithm (DETR).
    6. Choose a loss for masks when the object covers one pixel in a thousand.

**Prerequisites:** [Chapter 3](03-tensors-advanced.md) (broadcasting), [Chapter 8](08-losses-optimizers.md), [Chapter 13](13-cnns.md) (convolutions, the U-Net).

---

## 33.1 From "what" to "where"

A classifier answers one question about the whole picture. Three harder questions follow:

| Task | Answer | Typical network |
|---|---|---|
| Classification | "a disc" | [Chapter 13](13-cnns.md) |
| **Detection** | a list of boxes with class and score | CenterNet, YOLO, Faster R-CNN, DETR |
| **Semantic segmentation** | a class for every pixel | U-Net, DeepLab |
| **Instance segmentation** | a mask for every single object | Mask R-CNN |

The difficulty of detection is that the *number* of answers isn't known. A network has an output of fixed size. So every detector produces many candidates, most of which have to say "nothing here", and the art lies in the bookkeeping: which candidate is responsible for which object?

**Boxes** come in two formats: corners $(x_1,y_1,x_2,y_2)$, good for computing overlaps, and centre with size $(c_x,c_y,w,h)$, good for learning. Confusing them is the most frequent bug in this field, and it raises no error message.

**Overlap.** The *intersection over union* compares two boxes: $\mathrm{IoU}=|A\cap B|/|A\cup B|$, between 0 and 1. From 0.5 on people say "roughly right", and 0.9 is hard to beat by hand.

**Duplicates.** Neighbouring candidates see the same object. **Non-maximum suppression** (NMS) keeps the best one, removes all others that overlap with it by more than a threshold, and repeats.

```python
import torch

def box_iou(a, b):
    """IoU of every box in a (N, 4) with every box in b (M, 4); corners x1, y1, x2, y2."""
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)                    # clamp: no overlap must give 0, not a product of negatives
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(-1)
    return inter / (area(a)[:, None] + area(b)[None] - inter)

def nms(boxes, scores, thr=0.5):
    order, keep = scores.argsort(descending=True), []
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(int(i))
        order = rest[box_iou(boxes[i][None], boxes[rest])[0] <= thr]
    return keep

boxes = torch.tensor([[10., 10, 50, 50], [12, 12, 52, 52], [60, 60, 90, 90], [11, 8, 49, 51], [30, 30, 70, 70]])
scores = torch.tensor([0.90, 0.80, 0.75, 0.60, 0.55])
print(box_iou(boxes, boxes).round(decimals=2))
print("kept:", nms(boxes, scores))
far = box_iou(torch.tensor([[0., 0, 1, 1]]), torch.tensor([[2., 2, 3, 3]]))
print("no overlap:", far.item())
```

**What you should see.** The boxes 0, 1 and 3 overlap by more than 80 %, so only the best of them survives. Box 4 overlaps with the first one by only 14 % and stays. Notice the `clamp`: without it, two boxes that miss each other in *both* directions would have a positive "intersection", the product of two negative numbers.

In practice use `torchvision.ops.nms` and `torchvision.ops.box_iou`: they do the same in C++ and CUDA.

---

## 33.2 Who is responsible?

**Anchors.** The older answer (Faster R-CNN, SSD, early YOLO) covers the picture with thousands of standard boxes in several sizes and shapes. An anchor becomes *positive* if its IoU with an object is above 0.5 or 0.7, and learns the correction

$$
t_x=\frac{c_x-a_x}{a_w},\quad t_y=\frac{c_y-a_y}{a_h},\quad t_w=\log\frac{w}{a_w},\quad t_h=\log\frac{h}{a_h}.
$$

Dividing by the size makes the targets similar for large and small objects, and the logarithm guarantees a positive size after `exp`. The price is a dozen hyperparameters: sizes, shapes, thresholds.

**Centres.** The newer answer needs no anchors: *the grid cell that contains the centre of the object is responsible*. The network predicts for each cell of a coarse grid

- a **heat map** for each class: how sure are you that a centre lies here?
- the **offset** of the centre inside the cell, which repairs the coarse grid,
- the **logarithm of width and height**.

**The rare positives.** Of the 144 cells in our example one to three contain a centre. With an ordinary cross-entropy the many easy "nothing" cells dominate the gradient. The **focal loss** (Lin et al., 2017) turns down the examples that are already right:

$$
L=-\begin{cases}(1-p)^2\log p&\text{at a centre}\\(1-t)^4\,p^2\log(1-p)&\text{elsewhere}\end{cases}
$$

An empty cell with $p=0.01$ counts $10^{-4}$ times as much as with the ordinary loss. The factor $(1-t)^4$ is kind to the *neighbours* of a centre ($t$ is a small bell curve around it), because an error of one cell isn't serious.

---

## 33.3 A detector from scratch

Pictures of 48 × 48 pixels with one to three bright squares and discs in noise. The network halves the picture twice, so the grid has 12 × 12 cells.

```python
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(0)
SIZE, STRIDE, CLASSES = 48, 4, ("square", "disc")
GRID = SIZE // STRIDE

def scene(n, gen):
    """n noisy images with one to three objects each. Returns images and lists of boxes (cx, cy, w, h) and classes."""
    yy, xx = torch.meshgrid(torch.arange(SIZE) + 0.5, torch.arange(SIZE) + 0.5, indexing="ij")
    imgs, boxes, labels = torch.zeros(n, 1, SIZE, SIZE), [], []
    for i in range(n):
        b, l = [], []
        for _ in range(int(torch.randint(1, 4, (1,), generator=gen))):
            for attempt in range(20):
                s = 8 + 10 * torch.rand(1, generator=gen).item()
                c = s / 2 + (SIZE - s) * torch.rand(2, generator=gen)
                if all((abs(c[0] - o[0]) > (s + o[2]) / 2) or (abs(c[1] - o[1]) > (s + o[2]) / 2) for o in b):
                    break
            else:
                continue
            k = int(torch.randint(0, 2, (1,), generator=gen))
            dx, dy = (xx - c[0]).abs(), (yy - c[1]).abs()
            mask = (dx < s / 2) & (dy < s / 2) if k == 0 else dx ** 2 + dy ** 2 < s ** 2 / 4
            imgs[i, 0][mask] = 0.6 + 0.4 * torch.rand(1, generator=gen).item()
            b.append([c[0].item(), c[1].item(), s, s]); l.append(k)
        boxes.append(torch.tensor(b)); labels.append(torch.tensor(l))
    return imgs + 0.15 * torch.randn(imgs.shape, generator=gen), boxes, labels

def targets(boxes, labels):
    """Heat map (one channel per class), offsets and log sizes at the cell that contains each centre."""
    n = len(boxes)
    heat, reg, on = torch.zeros(n, 2, GRID, GRID), torch.zeros(n, 4, GRID, GRID), torch.zeros(n, GRID, GRID, dtype=torch.bool)
    g = torch.arange(GRID) + 0.5
    for i in range(n):
        for (cx, cy, w, h), k in zip(boxes[i].tolist(), labels[i].tolist()):
            x, y = cx / STRIDE, cy / STRIDE
            ix, iy = min(int(x), GRID - 1), min(int(y), GRID - 1)
            blob = torch.exp(-((g[None] - x) ** 2 + (g[:, None] - y) ** 2) / 1.0)
            heat[i, k] = torch.maximum(heat[i, k], blob)
            heat[i, k, iy, ix] = 1.0
            reg[i, :, iy, ix] = torch.tensor([x - ix, y - iy, torch.tensor(w / STRIDE).log(), torch.tensor(h / STRIDE).log()])
            on[i, iy, ix] = True
    return heat, reg, on

def block(i, o, s=1): return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())

class Detector(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.body = nn.Sequential(block(1, c, 2), block(c, c), block(c, 2 * c, 2), block(2 * c, 2 * c), block(2 * c, 2 * c))
        self.heat, self.reg = nn.Conv2d(2 * c, 2, 1), nn.Conv2d(2 * c, 4, 1)
        nn.init.constant_(self.heat.bias, -3.0)                  # start with "nothing here" everywhere
    def forward(self, x):
        z = self.body(x)
        return self.heat(z), self.reg(z)

def loss_fn(heat, reg, t_heat, t_reg, on):
    p = heat.sigmoid().clamp(1e-5, 1 - 1e-5)
    pos = t_heat == 1
    focal = -torch.where(pos, (1 - p) ** 2 * p.log(), (1 - t_heat) ** 4 * p ** 2 * (1 - p).log()).sum() / on.sum()
    box = F.l1_loss(reg.permute(0, 2, 3, 1)[on], t_reg.permute(0, 2, 3, 1)[on])
    return focal + box

gen = torch.Generator().manual_seed(1)
X, B, L = scene(1500, gen)
TH, TR, ON = targets(B, L)
net = Detector(); opt = torch.optim.AdamW(net.parameters(), 3e-3)
EPOCHS = 12
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=EPOCHS * (1500 // 50))
for ep in range(EPOCHS):
    tot = 0.0
    for idx in torch.randperm(1500).split(50):
        loss = loss_fn(*net(X[idx]), TH[idx], TR[idx], ON[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(idx) / 1500
    if ep % 3 == 2: print(f"epoch {ep + 1:2d}: loss {tot:.3f}")

@torch.no_grad()
def detect(x, thr=0.05):
    """Peaks of the heat map become boxes: (image, class, score, x1, y1, x2, y2)."""
    heat, reg = net(x); p = heat.sigmoid()
    peak = (p == F.max_pool2d(p, 3, 1, 1)) & (p > thr)           # the maximum of its 3x3 neighbourhood: no NMS needed
    out = []
    for i, k, iy, ix in peak.nonzero().tolist():
        dx, dy, lw, lh = reg[i, :, iy, ix].tolist()
        cx, cy = (ix + dx) * STRIDE, (iy + dy) * STRIDE
        w, h = STRIDE * torch.tensor([lw, lh]).exp().numpy()
        out.append((i, k, p[i, k, iy, ix].item(), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
    return out

def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)

def average_precision(dets, boxes, labels, k, thr):
    truth = [[[(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), False] for (cx, cy, w, h), l in zip(b.tolist(), lab.tolist()) if l == k]
             for b, lab in zip(boxes, labels)]
    total, hits = sum(map(len, truth)), []
    for i, _, s, *b in sorted((d for d in dets if d[1] == k), key=lambda d: -d[2]):
        best = max(truth[i], key=lambda t: iou(b, t[0]), default=None)
        ok = best is not None and not best[1] and iou(b, best[0]) >= thr
        if ok: best[1] = True                                    # each object can be found only once
        hits.append(ok)
    tp = torch.tensor(hits, dtype=torch.float).cumsum(0)
    precision, recall = tp / torch.arange(1, len(tp) + 1), tp / total
    precision = precision.flip(0).cummax(0).values.flip(0)       # the envelope from the right
    return (precision * recall.diff(prepend=torch.zeros(1))).sum().item()

net.eval()
XT, BT, LT = scene(300, torch.Generator().manual_seed(2))
dets = detect(XT)
for thr in (0.5, 0.75, 0.9):
    print(f"AP at IoU {thr}: " + ", ".join(f"{CLASSES[k]} {average_precision(dets, BT, LT, k, thr):.3f}" for k in range(2)))
print("first image, truth:", [(CLASSES[k], [round(v) for v in b]) for b, k in zip(BT[0].tolist(), LT[0].tolist())])
print("first image, found:", [(CLASSES[k], round(s, 2), round((x1 + x2) / 2), round((y1 + y2) / 2), round(x2 - x1)) for i, k, s, x1, y1, x2, y2 in dets if i == 0])
```

**What you should see.** After about 20 seconds of training on a CPU nearly every object is found at an IoU of 0.5. At 0.75 it's still almost perfect. At 0.9 the numbers drop sharply. Think about why: for an object of 12 pixels, an error of one pixel in the width alone costs 8 % of the overlap. Small objects are judged harder by the same measure.

**Three details that matter**

1. `nn.init.constant_(self.heat.bias, -3.0)`. At the beginning the network says 5 % everywhere instead of 50 %. Without this the first steps consist of shouting down 288 false alarms per picture, and training can diverge.
2. The box loss is computed **only at the centres** (`[on]`). Elsewhere there is no right answer.
3. `peak = (p == max_pool2d(p, 3, 1, 1))` replaces NMS: a cell counts only if it's the highest among its eight neighbours.

---

## 33.4 Measuring a detector

Sort all the detections of a class by their score. Go down the list, and mark each one as a hit if it overlaps enough with an object *that hasn't been found yet*. A second detection of the same object is a false alarm. This gives precision and recall for each length of the list, and the **average precision** is the area under this curve.

- **The envelope.** The precision jumps up and down. By convention one takes, at each recall, the highest precision at this or any higher recall. That's the `flip`, `cummax`, `flip` in the code.
- **mAP** is the average over all classes. The COCO benchmark also averages over the IoU thresholds 0.50, 0.55, …, 0.95.
- A missed object never appears in the list. It lowers the largest recall that can be reached, and so the area.

A frequent mistake is to throw away the detections with low scores *before* the evaluation. They cost nothing in AP (they come last), but may contain objects. For the *use* of the detector, on the other hand, you do need a threshold, and you choose it according to the cost of a false alarm.

---

## 33.5 Detection as set prediction: DETR

Anchors, thresholds and NMS are rules made by hand. DETR (Carion et al., 2020) removes them. A transformer ([Chapter 15](15-attention-transformers.md)) turns $N=100$ learned vectors, the *queries*, into $N$ predictions, each with a box and a class, including the class "nothing". The loss first finds the best one-to-one assignment between predictions and objects (the *Hungarian algorithm*), and then compares the pairs. Unassigned predictions must say "nothing".

```python
import torch
from scipy.optimize import linear_sum_assignment

def match(logits, pred_boxes, labels, boxes, w_class=1.0, w_box=5.0):
    """DETR matching for one image: which prediction is responsible for which object?"""
    cost = -w_class * logits.softmax(-1)[:, labels] + w_box * torch.cdist(pred_boxes, boxes, p=1)
    i, j = linear_sum_assignment(cost.detach().numpy())
    return torch.as_tensor(i), torch.as_tensor(j)

logits = torch.tensor([[0.1, 2.0, 0.0], [3.0, 0.1, 0.0], [2.8, 0.2, 0.0], [0.0, 0.0, 4.0]])   # 2 classes + "nothing"
pred = torch.tensor([[0.70, 0.70, 0.2, 0.2], [0.21, 0.30, 0.1, 0.1], [0.25, 0.33, 0.1, 0.1], [0.5, 0.5, 0.5, 0.5]])
truth, labels = torch.tensor([[0.20, 0.30, 0.1, 0.1], [0.72, 0.69, 0.2, 0.2]]), torch.tensor([0, 1])
i, j = match(logits, pred, labels, truth)
target = torch.full((4,), 2); target[i] = labels[j]
print("pairs (prediction, object):", list(zip(i.tolist(), j.tolist())))
print("class targets:", target.tolist(), " loss", round(torch.nn.functional.cross_entropy(logits, target).item(), 3))
```

**What you should see.** Predictions 1 and 2 both lie close to object 0, but only the better one gets it. Prediction 2 is told to say "nothing". This teaches the network *not to produce duplicates*, and so NMS becomes unnecessary: the queries can look at each other through self-attention and agree on who takes which object.

The assignment itself isn't differentiated: it's a decision, made without gradients (`detach`). The first DETR needed 500 epochs, because in the beginning the assignment jumps around. Later versions (deformable attention, denoising queries) need about 12.

---

## 33.6 Masks

For **semantic segmentation** each pixel is a classification problem. The network needs a wide view for the meaning and fine resolution for the borders. The U-Net of [Chapter 13](13-cnns.md) combines both with its shortcuts.

**The wrong loss.** If an object covers 16 of 4096 pixels, "nothing anywhere" is right in 99.6 % of the pixels, and its cross-entropy is small. The **Dice loss** measures overlap instead:

$$
L_\text{Dice}=1-\frac{2\sum_ip_im_i+\varepsilon}{\sum_ip_i+\sum_im_i+\varepsilon}.
$$

```python
import torch
import torch.nn.functional as F

def dice_loss(logits, mask, eps=1.0):
    p = logits.sigmoid().flatten(1); m = mask.flatten(1)
    return (1 - (2 * (p * m).sum(1) + eps) / (p.sum(1) + m.sum(1) + eps)).mean()

mask = torch.zeros(1, 1, 64, 64); mask[..., 30:34, 30:34] = 1            # an object of 16 pixels in 4096
for name, value in (("nothing anywhere", -6.0), ("object found", None), ("object found, too large", "big")):
    logits = torch.full_like(mask, -6.0)
    if value is None: logits[mask == 1] = 6.0
    if value == "big": logits[..., 28:36, 28:36] = 6.0
    print(f"{name:24s} cross-entropy {F.binary_cross_entropy_with_logits(logits, mask):.4f}   Dice {dice_loss(logits, mask):.3f}")
```

**What you should see.** The cross-entropy prefers "nothing" (0.026) to a mask that finds the object but is a little too large (0.073). The Dice loss orders them as a person would. In practice one uses the *sum* of both: cross-entropy has the smoother gradients, and Dice keeps an eye on the small objects.

**Instance segmentation.** Two overlapping cells of the same class form one blob in a semantic mask. Mask R-CNN first detects boxes, cuts out the features of each box (`roi_align`), and predicts a small mask inside it. Another way, common in microscopy, is to predict for every pixel the direction to the centre of its object, and to group the pixels afterwards.

---

## 33.7 Worked example: how many cells per object?

*An object has a width of $w$ pixels, and the grid a stride of $s$. How accurate is the box without the offset head?*

The true centre lies anywhere in the cell. If you report the middle of the cell, the error in each direction is uniformly distributed in $[-s/2,s/2]$, on average $s/4$. For equal squares shifted by $(\delta_x,\delta_y)$ the intersection is $(w-\delta_x)(w-\delta_y)$. To first order $\mathrm{IoU}\approx1-\frac{2(\delta_x+\delta_y)}{w}$, on average $1-\frac{s}{w}$. For $w=12$ and $s=4$ that's 0.67: enough for AP at 0.5, but hopeless at 0.75. With the offset head the error is no longer limited by the grid. The same calculation tells you why small objects need fine grids, and why feature pyramids look for large objects on coarse ones and for small objects on fine ones.

---

## 33.8 Exercises with full solutions

**Exercise 33.1 ★★ (Generalised IoU).** For boxes that don't touch, the IoU is 0 and its gradient vanishes: the loss $1-\mathrm{IoU}$ doesn't know in which direction to push. The *generalised* IoU subtracts the share of the smallest enclosing box that neither of them covers. Write the loss, look at the gradient of two starting boxes, and let Adam move the far one onto the target.

??? success "Solution"

    ```python
    import torch

    def giou_loss(a, b):
        """1 - GIoU for matched pairs of corner boxes (N, 4)."""
        lt, rb = torch.maximum(a[:, :2], b[:, :2]), torch.minimum(a[:, 2:], b[:, 2:])
        inter = (rb - lt).clamp(min=0).prod(1)
        area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
        union = area(a) + area(b) - inter
        hull = (torch.maximum(a[:, 2:], b[:, 2:]) - torch.minimum(a[:, :2], b[:, :2])).prod(1)
        return 1 - inter / union + (hull - union) / hull

    target = torch.tensor([[6., 6, 10, 10]])
    for start in ([0., 0, 4, 4], [5., 5, 9, 9]):
        box = torch.tensor([start], requires_grad=True)
        loss = giou_loss(box, target)
        g = torch.autograd.grad(loss.sum(), box)[0]
        print(start, "loss", round(loss.item(), 3), "gradient", [round(v, 3) for v in g[0].tolist()])

    box = torch.tensor([[0., 0, 4, 4]], requires_grad=True)
    opt = torch.optim.Adam([box], 0.1)
    for step in range(400):
        loss = giou_loss(box, target).sum(); opt.zero_grad(); loss.backward(); opt.step()
    print("after 400 steps:", [round(v, 2) for v in box[0].tolist()], "loss", round(loss.item(), 4))
    ```

    The far box has a loss above 1 and a gradient that isn't zero: it pulls the lower right corner towards the target first, since that shrinks the uncovered area. After 400 steps the box sits on the target. With the plain IoU the first gradient would be exactly 0, and nothing would ever move.

**Exercise 33.2 ★★ (Soft NMS).** In a crowd two real objects can overlap strongly, and NMS deletes one of them. *Soft* NMS (Bodla et al., 2017) doesn't delete but lowers the score by the factor $e^{-\mathrm{IoU}^2/\sigma}$. Implement it, and test it on one duplicate and one real neighbour.

??? success "Solution"

    ```python
    import torch

    def soft_nms(boxes, scores, sigma=0.5, thr=0.05):
        boxes, scores, out = boxes.clone(), scores.clone(), []
        idx = torch.arange(len(boxes))
        while len(idx):
            k = scores.argmax(); i = int(idx[k])
            out.append((i, round(scores[k].item(), 3)))
            b = boxes[k]; keep = torch.arange(len(idx)) != k
            idx, boxes, scores = idx[keep], boxes[keep], scores[keep]
            lt, rb = torch.maximum(b[:2], boxes[:, :2]), torch.minimum(b[2:], boxes[:, 2:])
            inter = (rb - lt).clamp(min=0).prod(1)
            area = (boxes[:, 2:] - boxes[:, :2]).prod(1)
            iou = inter / ((b[2:] - b[:2]).prod() + area - inter)
            scores = scores * torch.exp(-iou ** 2 / sigma)
            keep = scores > thr
            idx, boxes, scores = idx[keep], boxes[keep], scores[keep]
        return out

    boxes = torch.tensor([[10., 10, 50, 50], [11, 10, 51, 50], [22, 10, 62, 50]])    # one duplicate, one real neighbour
    scores = torch.tensor([0.95, 0.90, 0.85])
    print(soft_nms(boxes, scores))
    ```

    The duplicate (box 1) falls from 0.90 to below 0.1, while the neighbour (box 2) keeps about half of its score. A single threshold can now separate them. After every round the scores change, so the maximum has to be searched again. A sort at the beginning isn't enough.

**Exercise 33.3 ★ (Counting candidates).** A detector works on pictures of 640 × 640 with grids of stride 8, 16 and 32, and with 3 anchors per cell. How many candidates does it produce? With 7 objects per picture and 5 positive candidates for each, what is the share of the positives?

??? success "Solution"

    $80^2+40^2+20^2=8400$ cells, times 3 gives 25,200 candidates. $7\cdot5=35$ positives are 0.14 %. That's why the loss needs either the focal factor or a sampling of the negatives.

**Exercise 33.4 ★★★ (Shifting masks).** You augment pictures by random flips and shifts. What has to be changed for (a) classification, (b) boxes, (c) masks, and what goes wrong when a mask is rotated with bilinear interpolation?

??? success "Solution"

    (a) Nothing, as long as the class doesn't depend on the orientation. (b) The corners move with the picture. After a horizontal flip $x_1'=W-x_2$ and $x_2'=W-x_1$: the corners swap roles. Boxes that leave the picture must be cut or dropped. (c) The mask undergoes exactly the same transformation. Bilinear interpolation between the classes 1 and 3 gives 2, a class that isn't there. Use nearest-neighbour interpolation for label maps. `torchvision.transforms.v2` treats pictures, boxes and masks consistently if they are wrapped as `tv_tensors`.

---

## 33.9 Projects

!!! example "Project 33.1 — Counting particles"
    Simulate electron-microscope pictures with 20 to 200 overlapping round particles of different sizes. Train the detector of this chapter with a finer grid, and compare count and size distribution with a classical method (threshold and watershed). At what overlap does each of them fail?

!!! example "Project 33.2 — DETR in miniature"
    Replace the heat map by ten queries and a two-layer transformer decoder. Use the matching of section 33.5. Compare the learning curves and explain why the centre-based detector learns faster on so few pictures.

---

## 33.10 Research frontier

| Open problem | Line of attack | Venues |
|---|---|---|
| Detecting classes that were never labelled ("open vocabulary") | Aligning region features with text embeddings, pseudo-labels from large models | CVPR, ICCV, ECCV |
| Reliable masks with uncertainty in medicine and microscopy | Several annotators, conformal prediction for sets of pixels | MICCAI, Medical Image Analysis |
| Detection from few examples in science | Promptable foundation models, simulation as training data | NeurIPS, Nature Methods |

---

## 33.11 Summary

* Boxes: corners for overlap, centre and log size for learning. IoU with `clamp`.
* Someone must be responsible: anchors, centre cells, or an optimal assignment.
* Most candidates are empty. Use a focal loss and start with a negative bias.
* AP is the area under precision and recall, with each object counted once.
* For small masks combine cross-entropy and Dice.

**Further reading:** T.-Y. Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017. X. Zhou, D. Wang, P. Krähenbühl, "Objects as Points", arXiv:1904.07850. N. Carion et al., "End-to-End Object Detection with Transformers", ECCV 2020. K. He et al., "Mask R-CNN", ICCV 2017.
