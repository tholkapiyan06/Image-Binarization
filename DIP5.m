clc;
clear;
close all;

%% === Step 1: Load Image ===
[filename, pathname] = uigetfile({'*.jpg;*.png;*.bmp;*.tif'}, 'Select a Document Image');
if isequal(filename, 0)
    disp('User cancelled file selection');
    return;
end
img = imread(fullfile(pathname, filename));
figure, imshow(img), title('Original Document Image');

%% === Step 2: Convert to LAB Color Space for Better Contrast ===
lab = rgb2lab(img);
L = lab(:, :, 1); % Luminance channel
figure, imshow(uint8(L)), title('Luminance Channel (LAB)');

%% === Step 3: Preprocessing ===
gray = adapthisteq(uint8(L)); % Enhance contrast
gray = medfilt2(gray, [3 3]); % Denoise
figure, imshow(gray), title('Preprocessed Grayscale Image');

%% === Step 4: Feature Extraction (Color + Edge + Texture) ===
[Gx, Gy] = imgradientxy(gray);
gradientMag = sqrt(Gx.^2 + Gy.^2);

% Color features from original image
R = double(img(:,:,1)) / 255;
G = double(img(:,:,2)) / 255;
B = double(img(:,:,3)) / 255;

% Combine features
features = [R(:), G(:), B(:), double(gray(:))/255, gradientMag(:)/255];

%% === Step 5: Machine Learning (SVM Classification) ===
disp('Training enhanced SVM model...');

% Random subset for training
numPixels = numel(gray);
sampleIdx = randperm(numPixels, min(10000, numPixels));

trainFeatures = features(sampleIdx, :);
trainLabels = double(gray(sampleIdx) < graythresh(gray)*255); % Binary labels

% Train SVM model with RBF kernel
SVMModel = fitcsvm(trainFeatures, trainLabels, ...
    'KernelFunction', 'rbf', 'BoxConstraint', 1, 'KernelScale', 'auto');

% Predict labels for all pixels
predLabels = predict(SVMModel, features);
binaryImg = reshape(predLabels, size(gray));

figure, imshow(binaryImg), title('SVM-based Binarized Image (Enhanced Features)');

%% === Step 6: Post-Processing ===
binaryImg = imclose(binaryImg, strel('disk', 1));
binaryImg = imopen(binaryImg, strel('disk', 1));
binaryImg = bwareaopen(binaryImg, 100);
binaryImg = imfill(binaryImg, 'holes');

figure, imshow(binaryImg), title('Cleaned Binarized Image (Final)');

%% === Step 7: Overlay on Original (Colored Output) ===
colorOverlay = img;
colorOverlay(:,:,1) = uint8(double(img(:,:,1)) .* binaryImg);
colorOverlay(:,:,2) = uint8(double(img(:,:,2)) .* binaryImg);
colorOverlay(:,:,3) = uint8(double(img(:,:,3)) .* binaryImg);

figure, imshow(colorOverlay), title('Colored Text Extraction Result');

%% === Step 8: OCR (Text Extraction) ===
try
    ocrResults = ocr(binaryImg);
    extractedText = ocrResults.Text;
    disp('==================== Extracted Text ====================');
    disp(extractedText);
catch
    warning('OCR function requires Computer Vision Toolbox.');
    extractedText = '';
end

%% === Step 9: Save Outputs ===
imwrite(binaryImg, 'Binarized_SVM_Enhanced.png');
imwrite(colorOverlay, 'Color_Text_Extraction.png');
if ~isempty(extractedText)
    fid = fopen('Extracted_Text_SVM_Enhanced.txt', 'w');
    fprintf(fid, '%s', extractedText);
    fclose(fid);
end

disp('✅ Enhanced color-based binarization completed!');
