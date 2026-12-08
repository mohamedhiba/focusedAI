# Presentation script (about 7 minutes)

Slide titles in bold; times are cumulative. About 130 words per minute.

**1. Title**

[0:00 to 0:10] Hi, I'm Mohamed. My project asks whether optical flow can make a webcam look-away detector both faster and more reliable.

**2. The story of this project in five steps**

[0:10 to 0:45] Here is the whole talk in five steps. A detector that judges each webcam frame on its own flickers, and smoothing it makes it late. My idea was to let head motion, measured with Lucas-Kanade optical flow, decide how fast to react. In experiment one, with the original classifier, that fusion did not beat plain smoothing. When I looked into why, the classifier turned out to be close to a coin flip on my webcam. So in experiment two I fine-tuned it: the score doubled, but motion gating still added nothing. The footer shows which part of the report each slide covers.

**3. Why: attention alerts must be timely and trustworthy**

[0:45 to 1:15] Why this matters. focusedAI is a study tool that flags when you stop paying attention. Deciding frame by frame gives 76 false alarms per minute. The deployed smoothing fixes that, but then misses 82 percent of real look-aways. A tool that nags for nothing gets switched off, and one that reacts late is useless. So the real problem is timing: when do you look away, and when do you come back?

**4. What: decide on screen or away, frame by frame**

[1:15 to 1:50] Formally: every frame, the method says on screen or away, and I compare its switches with transitions I labelled by hand. I judge three numbers: false switches per minute, missed transitions within one second, and latency. My hypothesis: real look-aways come with head motion, and flicker does not. So I measure head motion with optical flow and use it to decide how fast the decision may change, while keeping the classifier frozen.

**5. Related work: what has been done**

[1:50 to 2:25] Related work. Engagement recognition from faces gives one label per image or clip, not the moment attention changes. Gaze and head-pose estimators answer where you look, but need trained models. Optical flow is classic, and sparse Lucas-Kanade is cheap enough to run next to a classifier on a laptop. Two-stream networks showed that motion adds information beyond single frames. I use a much simpler, rule-based fusion, and event-based metrics.

**6. Measuring head motion with Lucas–Kanade optical flow**

[2:25 to 3:05] How I measure head motion. A Haar cascade finds the face. Inside it I pick Shi-Tomasi corners, points that are easy to track. Lucas-Kanade assumes each point keeps its brightness and solves for its motion by least squares, with an image pyramid for large moves. A forward-backward check drops bad tracks. The median motion divided by the face width gives one number per frame that does not depend on the distance to the camera. I also record whether the face disappeared. All of this takes about four milliseconds per frame.

**7. Three ways to decide**

[3:05 to 3:45] Three ways to decide. The baseline averages the classifier's probability over time and switches with two thresholds. My proposed fusion, FlowGated, is the same filter, but it reacts fast while the head moves and smooths hard while it is still. FlowReturn ignores the classifier: a quick head movement means away, and moving back the way you came means back. Every method gets the same grid search.

**8. Experiment 1: the fusion does not beat smoothing**

[3:45 to 4:30] Experiment one: twelve webcam clips, nine and a half minutes, 130 transitions I placed by hand, with four-fold cross-validation, so every clip is scored by settings that never saw it. The raw classifier flickers 76 times a minute. The baseline misses 75 percent. FlowGated is not significantly better than the baseline on any metric. Motion alone, FlowReturn, has the best F1 and reacts fastest, although against the baseline that difference is not significant either. Adding head rotation did not help.

**9. Why? A near-chance classifier and small head turns**

[4:30 to 5:10] Why didn't the fusion work? Look at the middle panel: during the shaded look-aways, the classifier's probability barely moves. Its AUC on my webcam is 0.63, close to a coin flip. The gate opens when the head moves, but there is no evidence to let through. And motion alone has limits too: a threshold that catches 77 percent of head turns also fires 19 times a minute while I am just working, and eye-only glances barely move the head.

**10. Experiment 2: a better classifier doubles the score**

[5:10 to 5:55] So I tested that explanation. I fine-tuned the classifier on my own clips with the same folds, so each clip is scored by a model that never saw it. That took about twenty seconds per fold on a GPU. AUC went from 0.63 to 0.93, and plain smoothing more than doubled its score, from 0.28 to 0.64. So the classifier was the bottleneck. But motion still did not help: once tuned, the gate stays mostly closed, and even the simplest OR-fusion gave no significant gain. One caveat: this is one person.

**11. Conclusions and discussion**

[5:55 to 6:45] To conclude. Optical flow works: it tracks the face in almost every frame at four milliseconds, and with the weak classifier, motion alone was the best signal. But gating the classifier with motion did not beat plain smoothing, with either classifier. The real bottleneck was the classifier itself. Next steps: train on many people and test on new ones, track the iris for eye-only glances, and try a learned fusion instead of hand-made rules.

**12. Thank you**

[6:45 to 7:00] Thank you. The demo is online, and you can switch between the original and the fine-tuned classifier. I'm happy to take questions.

**Backup slides** (only if asked): trade-off curves, system pipeline, data and evaluation setup.
