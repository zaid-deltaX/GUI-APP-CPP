#include "DetectorWrapper.h"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>

DetectorWrapper::DetectorWrapper()
    : env(ORT_LOGGING_LEVEL_WARNING, "Yolo"),
      runOptions(nullptr),
      inputWidth(640),
      inputHeight(640),
      confidenceThreshold(0.4f),
      iouThreshold(0.5f),
      lastInferenceTimeMs(0.0),
      lastDetections(0)
{
}

bool DetectorWrapper::initialize(
    const std::string& modelPath,
    const std::string& classesPath
)
{
    std::ifstream file(classesPath);

    if(!file.is_open())
    {
        std::cout << "Failed to open class names file: " << classesPath << std::endl;
        return false;
    }

    std::string line;

    while(std::getline(file, line))
    {
        if(!line.empty())
        {
            classNames.push_back(line);
        }
    }

    if(classNames.empty())
    {
        std::cout << "Class names file is empty: " << classesPath << std::endl;
        return false;
    }

    try
    {
        sessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        sessionOptions.SetIntraOpNumThreads(1);

        session = std::make_unique<Ort::Session>(
            env,
            modelPath.c_str(),
            sessionOptions
        );

        Ort::AllocatorWithDefaultOptions allocator;

        const size_t inputCount = session->GetInputCount();
        inputNameStrings.clear();
        inputNames.clear();

        for(size_t i = 0; i < inputCount; ++i)
        {
            Ort::AllocatedStringPtr name = session->GetInputNameAllocated(i, allocator);
            inputNameStrings.emplace_back(name.get());
        }

        for(const std::string& name : inputNameStrings)
        {
            inputNames.push_back(name.c_str());
        }

        const size_t outputCount = session->GetOutputCount();
        outputNameStrings.clear();
        outputNames.clear();

        for(size_t i = 0; i < outputCount; ++i)
        {
            Ort::AllocatedStringPtr name = session->GetOutputNameAllocated(i, allocator);
            outputNameStrings.emplace_back(name.get());
        }

        for(const std::string& name : outputNameStrings)
        {
            outputNames.push_back(name.c_str());
        }

        cv::Mat warmup = cv::Mat::zeros(inputHeight, inputWidth, CV_8UC3);
        detect(warmup);

        return true;
    }
    catch(const std::exception& e)
    {
        std::cout << "CreateSession failed: " << e.what() << std::endl;
        return false;
    }
}

cv::Mat DetectorWrapper::preprocess(
    const cv::Mat& frame,
    float& scale
) const
{
    cv::Mat rgb;
    cv::cvtColor(frame, rgb, cv::COLOR_BGR2RGB);

    const float scaleX = inputWidth / static_cast<float>(frame.cols);
    const float scaleY = inputHeight / static_cast<float>(frame.rows);
    const float resizeScale = std::min(scaleX, scaleY);

    const int resizedWidth = static_cast<int>(frame.cols * resizeScale);
    const int resizedHeight = static_cast<int>(frame.rows * resizeScale);

    cv::Mat resized;
    cv::resize(rgb, resized, cv::Size(resizedWidth, resizedHeight));

    cv::Mat padded = cv::Mat::zeros(inputHeight, inputWidth, CV_8UC3);
    resized.copyTo(padded(cv::Rect(0, 0, resizedWidth, resizedHeight)));

    scale = 1.0f / resizeScale;

    return padded;
}

std::vector<DetectorWrapper::Detection> DetectorWrapper::postprocess(
    const float* output,
    const std::vector<int64_t>& outputShape,
    const cv::Size& originalSize,
    float scale
) const
{
    std::vector<int> classIds;
    std::vector<float> confidences;
    std::vector<cv::Rect> boxes;

    const int attributes = static_cast<int>(outputShape[1]);
    const int candidates = static_cast<int>(outputShape[2]);
    const int classCount = static_cast<int>(classNames.size());

    for(int i = 0; i < candidates; ++i)
    {
        float maxScore = 0.0f;
        int classId = -1;

        for(int c = 0; c < classCount; ++c)
        {
            const float score = output[(4 + c) * candidates + i];

            if(score > maxScore)
            {
                maxScore = score;
                classId = c;
            }
        }

        if(maxScore < confidenceThreshold)
        {
            continue;
        }

        const float x = output[0 * candidates + i];
        const float y = output[1 * candidates + i];
        const float w = output[2 * candidates + i];
        const float h = output[3 * candidates + i];

        int left = static_cast<int>((x - 0.5f * w) * scale);
        int top = static_cast<int>((y - 0.5f * h) * scale);
        int width = static_cast<int>(w * scale);
        int height = static_cast<int>(h * scale);

        left = std::max(0, std::min(left, originalSize.width - 1));
        top = std::max(0, std::min(top, originalSize.height - 1));
        width = std::max(1, std::min(width, originalSize.width - left));
        height = std::max(1, std::min(height, originalSize.height - top));

        classIds.push_back(classId);
        confidences.push_back(maxScore);
        boxes.emplace_back(left, top, width, height);
    }

    std::vector<int> nmsResult;
    cv::dnn::NMSBoxes(boxes, confidences, confidenceThreshold, iouThreshold, nmsResult);

    std::vector<Detection> detections;

    for(int index : nmsResult)
    {
        detections.push_back({
            classIds[index],
            confidences[index],
            boxes[index]
        });
    }

    return detections;
}

cv::Mat DetectorWrapper::detect(
    const cv::Mat& frame
)
{
    cv::Mat outputFrame = frame.clone();

    if(!session)
    {
        return outputFrame;
    }

    float scale = 1.0f;
    cv::Mat inputImage = preprocess(frame, scale);

    std::vector<float> inputTensorValues(3 * inputWidth * inputHeight);

    for(int c = 0; c < 3; ++c)
    {
        for(int y = 0; y < inputHeight; ++y)
        {
            for(int x = 0; x < inputWidth; ++x)
            {
                inputTensorValues[c * inputWidth * inputHeight + y * inputWidth + x] =
                    inputImage.at<cv::Vec3b>(y, x)[c] / 255.0f;
            }
        }
    }

    std::vector<int64_t> inputShape = {1, 3, inputHeight, inputWidth};

    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU),
        inputTensorValues.data(),
        inputTensorValues.size(),
        inputShape.data(),
        inputShape.size()
    );

    const auto inferenceStart = std::chrono::steady_clock::now();

    std::vector<Ort::Value> outputTensors = session->Run(
        runOptions,
        inputNames.data(),
        &inputTensor,
        1,
        outputNames.data(),
        outputNames.size()
    );

    const auto inferenceEnd = std::chrono::steady_clock::now();
    lastInferenceTimeMs = std::chrono::duration<double, std::milli>(
        inferenceEnd - inferenceStart
    ).count();

    Ort::TensorTypeAndShapeInfo outputInfo =
        outputTensors.front().GetTensorTypeAndShapeInfo();

    std::vector<int64_t> outputShape = outputInfo.GetShape();
    const float* output = outputTensors.front().GetTensorData<float>();

    std::vector<Detection> detections =
        postprocess(output, outputShape, frame.size(), scale);

    lastDetections = static_cast<int>(detections.size());

    for(const Detection& detection : detections)
    {
        if(detection.classId < 0 || detection.classId >= static_cast<int>(classNames.size()))
        {
            continue;
        }

        cv::rectangle(outputFrame, detection.box, cv::Scalar(0, 255, 0), 2);

        const std::string label =
            classNames[detection.classId]
            + " "
            + cv::format("%.2f", detection.confidence);

        int baseline = 0;
        cv::Size textSize = cv::getTextSize(
            label,
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            1,
            &baseline
        );

        const int labelTop = std::max(0, detection.box.y - textSize.height - 10);

        cv::rectangle(
            outputFrame,
            cv::Point(detection.box.x, labelTop),
            cv::Point(detection.box.x + textSize.width, detection.box.y),
            cv::Scalar(0, 255, 0),
            cv::FILLED
        );

        cv::putText(
            outputFrame,
            label,
            cv::Point(detection.box.x, std::max(12, detection.box.y - 5)),
            cv::FONT_HERSHEY_SIMPLEX,
            0.5,
            cv::Scalar(0, 0, 0),
            1
        );
    }

    return outputFrame;
}

double DetectorWrapper::lastInferenceMs() const
{
    return lastInferenceTimeMs;
}

int DetectorWrapper::lastDetectionCount() const
{
    return lastDetections;
}
