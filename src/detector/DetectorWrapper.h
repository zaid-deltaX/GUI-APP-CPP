#ifndef DETECTORWRAPPER_H
#define DETECTORWRAPPER_H

#include <memory>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

class DetectorWrapper
{
public:
    DetectorWrapper();

    bool initialize(
        const std::string& modelPath,
        const std::string& classesPath
    );

    cv::Mat detect(
        const cv::Mat& frame
    );

    double lastInferenceMs() const;

    int lastDetectionCount() const;

private:
    struct Detection
    {
        int classId;
        float confidence;
        cv::Rect box;
    };

    cv::Mat preprocess(
        const cv::Mat& frame,
        float& scale
    ) const;

    std::vector<Detection> postprocess(
        const float* output,
        const std::vector<int64_t>& outputShape,
        const cv::Size& originalSize,
        float scale
    ) const;

    Ort::Env env;
    Ort::SessionOptions sessionOptions;
    std::unique_ptr<Ort::Session> session;
    Ort::RunOptions runOptions;

    std::vector<std::string> inputNameStrings;
    std::vector<std::string> outputNameStrings;
    std::vector<const char*> inputNames;
    std::vector<const char*> outputNames;

    std::vector<std::string> classNames;

    int inputWidth;
    int inputHeight;
    float confidenceThreshold;
    float iouThreshold;

    double lastInferenceTimeMs;
    int lastDetections;
};

#endif
