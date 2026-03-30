import re
import matplotlib.pyplot as plt

def extract_values(pattern, line, values):
    match = pattern.search(line)
    if match:
        value = float(match.group(1))
        values.append(value)

def process_metric(lines, idx, metric_type, AP, AR):
    metric_lines = lines[idx+1: idx+13]
    matches = re.findall(r'(Average Precision|Average Recall).* = (-?\d+\.\d+)', "".join(metric_lines))
    for i, match in enumerate(matches):
        if match[0] == "Average Precision":
            AP[i].append(float(match[1]))
        elif match[0] == "Average Recall":
            AR[i%6].append(float(match[1]))

if __name__ == "__main__":
    log_file = "log.txt"

    # Maching regex patterns
    epoch_iter_pattern = re.compile(r"Epoch: \[(\d+)\].*\[(\d+/\d+)\]")
    loss_pattern = re.compile(r"loss: (\d+\.\d+)")
    loss_rpn_objectness_pattern = re.compile(r"loss_objectness: (\d+\.\d+)")
    loss_rpn_box_reg_pattern = re.compile(r"loss_rpn_box_reg: (\d+\.\d+)")
    loss_classifier_pattern = re.compile(r"loss_classifier: (\d+\.\d+)")
    loss_box_reg_pattern = re.compile(r"loss_box_reg: (\d+\.\d+)")
    loss_mask_pattern = re.compile(r"loss_mask: (\d+\.\d+)")
    
    epochs = []
    iters = []
    losses = []
    loss_classifiers = []
    loss_box_regs = []
    loss_rpn_objectnesses = []
    loss_rpn_box_regs = []
    loss_masks = []

    AP_bbox = [[],[],[],[],[],[]]
    AR_bbox = [[],[],[],[],[],[]]

    AP_segm = [[],[],[],[],[],[]]
    AR_segm = [[],[],[],[],[],[]]

    with open(log_file, "r") as f:
        lines = f.readlines()
        for idx, line in enumerate(lines):
            epoch_iter_match = epoch_iter_pattern.search(line)
            if epoch_iter_match:
                epoch = int(epoch_iter_match.group(1))
                epochs.append(epoch)
                iter = int(epoch_iter_match.group(2)[0:-3])
                iter = iter + 1 + (epoch) * 60
                iters.append(iter)
                # get loss values
                extract_values(loss_pattern, line, losses)
                extract_values(loss_classifier_pattern, line, loss_classifiers)
                extract_values(loss_box_reg_pattern, line, loss_box_regs)
                extract_values(loss_rpn_objectness_pattern, line, loss_rpn_objectnesses)
                extract_values(loss_rpn_box_reg_pattern, line, loss_rpn_box_regs)
                extract_values(loss_mask_pattern, line, loss_masks)
            if "IoU metric: bbox" in line:
                process_metric(lines, idx, "bbox", AP_bbox, AR_bbox)
            if "IoU metric: segm" in line:
                process_metric(lines, idx, "segm", AP_segm, AR_segm)

    # Plot training loss
    plt.figure(figsize=(15, 10))
    plt.title("Training Loss")
    plt.plot(iters, losses, label="loss", color='green', linewidth=3)
    plt.plot(iters, loss_rpn_objectnesses, label="loss_rpn_objectness")
    plt.plot(iters, loss_rpn_box_regs, label="loss_rpn_box_reg", color='blue')
    plt.plot(iters, loss_classifiers, label="loss_classifier", color='orange')
    plt.plot(iters, loss_box_regs, label="loss_box_reg", color='purple')
    plt.plot(iters, loss_masks, label="loss_mask", color='red')
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig("train_loss.png")
    print(f"Save train loss figure to train_loss.png")

    # Plot AP and AR
    AP_labels = ["AP@[IoU=0.50:0.95|area=all|maxDets=100]", 
                    "AP@[IoU=0.50|area=all|maxDets=100]", 
                    "AP@[IoU=0.75|area=all|maxDets=100]", 
                    "AP@[IoU=0.50:0.95|area= small|maxDets=100]", 
                    "AP@[IoU=0.50:0.95|area=medium|maxDets=100]", 
                    "AP@[IoU=0.50:0.95|area=large|maxDets=100]"]
    AR_labels = ["AR@[IoU=0.50:0.95|area=all|maxDets=1]",
                    "AR@[IoU=0.50:0.95|area=all|maxDets= 10]",
                    "AR@[IoU=0.50:0.95|area=all|maxDets=100]",
                    "AR@[IoU=0.50:0.95|area=small|maxDets=100]",
                    "AR@[IoU=0.50:0.95|area=medium|maxDets=100]",
                    "AR@[IoU=0.50:0.95|area=large|maxDets=100]"]
    plt.figure(figsize=(20, 12))

    plt.subplot(2, 2, 1)
    plt.title("Bounding Box Average Precision")
    for i in range(6):
        plt.plot(range(1, 11), AP_bbox[i], label=AP_labels[i])
    plt.xlabel("Epoch")
    plt.ylabel("Average Precision")

    plt.subplot(2, 2, 2)
    plt.title("Bounding Box Average Recall")
    for i in range(6):
        plt.plot(range(1, 11), AR_bbox[i], label=AR_labels[i])
    plt.xlabel("Epoch")
    plt.ylabel("Average Recall")

    plt.subplot(2, 2, 3)
    plt.title("Segmentation Average Precision")
    for i in range(6):
        plt.plot(range(1, 11), AP_segm[i], label=AP_labels[i])
    plt.xlabel("Epoch")
    plt.ylabel("Average Precision")

    plt.subplot(2, 2, 4)
    plt.title("Segmentation Average Recall")
    for i in range(6):
        plt.plot(range(1, 11), AR_segm[i], label=AR_labels[i])
    plt.xlabel("Epoch")
    plt.ylabel("Average Recall")

    plt.legend(loc='lower center', bbox_to_anchor=(0.5, -0.3), ncol=2)
    plt.savefig("train_ap_ar.png")
    print(f"Save train AP and AR figure to train_ap_ar.png")