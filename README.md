# CPSC_4800
Work for CPSC 4800: Computer Vision final project.

For our final project, we created a diving image classifier. In diving, there are multiple body positions that a diver might occupy at any point in the air. These include tuck (squeezing into a ball while grabbing the shins with bent knees), pike (squeezing in half while grabbing underneath the legs, keeping them straight), straight (body in a fully straight line), and twisting (twisting along a vertical axis, usually with arms "wrapped" above/around head/chest). Each is distinctly identifiable from a glance to a human, despite similarities. We aimed to create a model so that a computer can also identify these positions given any image of a diver midair.

Note: twisting isn't a "position" the same way that tuck, pike, and straight are in diving. Usually, a twisting dive contains multiple positions - a diver may start piking, then open up straight before twisting, then may pike again afterwards. But, it is a distinct visual body position which should be able to be classified in the same way, so it has been included.

Note also: We also included a limited supply of "other" labeled frames in our dataset. These were meant to cover the time where the diver is midair, but either between the listed positions or displaying none of them. After a few practices, we stopped labeling the "other" position, because labeling between each position is quite laborious for little real impact on the classifier.

## Files
annotate.py: opens videos from videos folder, uses keyboard keys to label segments of the video as tuck, pike, straight, twisting, or other. Saves the series of frames labeled as a position to annotations.csv.

extract.py: uses annotations.csv file alongside videos in videos folder to separate individual frames of video and place into respective position subfolders within dataset/ folder.

roi.py: opens a window on a given image for selecting where the diver might occupy space in the air for that image's original video. Writes the coordinates selected to the terminal.

crop.py: crops every frame in dataset/ to the coordinates specified in the video_rois set, based off the roi.py use previously. Creates new cropped copies in dataset_cropped/ for each frame.

training.py: uses the dataset_cropped/ images to train a model for identifying position based on an image of a diver midair. Creates diving_model.pth.

classify.py: classifies a given image filepath as tuck, pike, straight, twisting, or other based on diving_model.pth, created by the training step.

evaluate.py: evaluates the created diving_model.pth for multiple performance metrics, and creates confusion matrices.

## Usage Instructions
annotate.py: 
 * space bar: toggles pause/play
 * a: previous frame
 * d: next frame
 * f: back 1 second
 * h: fwd 1 second
 * j: back 3 seconds
 * l: fwd 3 seconds
 * s: set start point for labeling section of video (also pauses if playing)
 * w: label section as twisting
 * t: label section as tuck
 * i: label section as straight
 * o: label section as "other"
 * p: label section as pike

After using annotate.py via "python annotate.py videos/{video_name}", use extract.py via "python extract.py".
This will extract all frame sections from annotations.csv which have not yet been extracted to their proper folder within dataset/.

Then, open the dataset/ folder in your file explorer. Scroll through each frame to ensure that every image is placed in the proper folder, and nothing was accidentally mislabeled. For tuck, pike, twisting, and straight, this is fairly straightforward. For "other," label starts and transitions in dives that don't fit neatly into other sections. This may not have as much data, but as long as the model has some category to place images that aren't one of the other options into, it is good. 

Run "python roi.py" with a photo path from each practice session and use the mouse to mark the region that divers might be in the air. Take the coordinates output on the terminal and add to the set in crop.py, alongside the video name, so that each video gets cropped to that region. Run "python crop.py" to create the dataset_cropped files which will be given to the model for training.

I originally planned to add another cropping step which uses YOLO to detect humans and crop further to the diver themself midair for each image. But before this, I tested without to see if I could get a decent accuracy without the extra effort, which would be considerable due to the fact that videos often contain other people in the foreground and background which would confuse the YOLO detector.

Training can be run with "python training.py". This takes quite a while - 10 epochs over the many images.

Then, the output diving_model.pth can be tested on any of the photos in the test_photos folder, which in their file names contain the correct position.

Run "python evaluate.py" after training to test the generated diving_model on the dataset again to evaluate it based on a few metrics.

With the current state, it seems to work fairly well for tuck, pike, and straight images which are of a decent resolution and have a distinct separation between the diver and the background. On uneven backgrounds and blurry or pixelated images, the model is less effective. Sometimes, it is very confidently incorrect. It seems to have a particularly hard time with twisters. This is fair, since one of the only distinguishing features between straight and twisting is the arm position, but it often thinks a twisting position is tuck or pike, with fairly high confidence, while leaving twisting as low as 0.01% in the case of "ryan_twist". Then, there are some that essentially baffle me - it is 85% certain that the "tyler_tuck" image, which is a pretty clear tuck, is a pike. Clearly, there are issues, but the root cause is harder to pinpoint.


## What's not in the repo/submission
The videos used to create the dataset/ images are not included in this repository on GitHub, because they are too large to be pushed. The videos for "practice1" through "practice5" are videos taken from a iPhone camera placed at various angles in the Kiphuth Exhibition Pool for most of the duration of a few of our team's practices. Recordings were taken at 1080p, 60fps. 

The rest of the videos are named based on the diver they feature, or the location and/or time of the video of the divers. These videos consist of screen recordings I have taken on my phone over the years of exemplary dives for my own comparison and study of technique, so they were already available to me. Some remain available in instagram posts and highlights, Youtube, or elsewhere, and some are now harder to find. Being a male diver, all of these videos are of other male divers, unlike the practice videos which feature both men and women. So, this likely does create some issues with biases in the model.

The repo does feature all images in the dataset_cropped/ folder, but I have not included those images in the submission because there are thousands of images, which would be far too much for Gradescope.


## Future Plans
I plan to keep working on this project after this semester. To increase the accuracy of the model, especially for unfamiliar images with complicated backgrounds, I have a few ideas. 

First, implementing YOLO detection to better crop the dataset could help. Since YOLO will select the region it detects most as a person, I likely have to modify its behavior to choose instead the region it leasts suspects is a person while still being over a certain threshold. 

Next, though I expect that to help, I don't think it will solve all issues. I think the background inconsistency is likely a large source of error for the model. So, I plan to look into segmentation techniques to separate the cropped diver from the background of the image. This may be difficult for frames where the diver is rotating quickly, creating blurred edges, or on videos taken from a distance of low resolution camera which result in low quality frames, but I expect that it would greatly help the model's accuracy.

Finally, once I have the model working more accurately for identifying positions, I would like to expand from a classifier to something more advanced which has the capability to take as input an entire video and classify the dive position, number of somersaults, and number of twists. If I could do this, I would be able to automatically classify any dive video by its standardized dive number, which would be helpful personally for sorting videos and also likely useful for others.
