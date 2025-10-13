#include <iostream>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <cmath>
#include <iomanip>
#include <thread>
#include <chrono>
#include <algorithm>
#include <limits>
#include <pcl/io/pcd_io.h>
#include <pcl/io/ply_io.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/filters/radius_outlier_removal.h>
#include <pcl/filters/passthrough.h>
#include <pcl/filters/conditional_removal.h>
#include <pcl/filters/bilateral.h>
#include <pcl/filters/approximate_voxel_grid.h>
#include <pcl/filters/random_sample.h>
#include <pcl/filters/uniform_sampling.h>
#include <pcl/filters/crop_box.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/visualization/cloud_viewer.h>
#include <pcl/common/common.h>
// 法向量估计相关头文件
#include <pcl/features/normal_3d.h>
#include <pcl/features/principal_curvatures.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/search/kdtree.h>

// 特征描述符相关头文件
#include <pcl/features/fpfh.h>
#include <pcl/features/pfh.h>
#include <pcl/features/shot.h>
#include <pcl/features/3dsc.h>
#include <pcl/features/vfh.h>
#include <pcl/features/esf.h>
#include <pcl/features/boundary.h>

// SIFT关键点检测相关头文件
#include <pcl/keypoints/sift_keypoint.h>


struct PointXYZ {
    float x, y, z;
};

// 函数声明
pcl::PointCloud<pcl::Normal>::Ptr estimateNormals(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud);
pcl::PointCloud<pcl::PrincipalCurvatures>::Ptr estimateCurvatures(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud);
pcl::PointCloud<pcl::FPFHSignature33>::Ptr computeFPFH(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
                                                      pcl::PointCloud<pcl::Normal>::Ptr normals);
void analyzeFeatures(pcl::PointCloud<pcl::FPFHSignature33>::Ptr fpfh_features);
void visualizePointCloudWithNormals(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, 
                                   pcl::PointCloud<pcl::Normal>::Ptr normals);
void visualizePointCloudWithCurvatures(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
                                     pcl::PointCloud<pcl::PrincipalCurvatures>::Ptr curvatures);
pcl::PointCloud<pcl::Boundary>::Ptr detectBoundaries(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, 
                                                     pcl::PointCloud<pcl::Normal>::Ptr normals);
void visualizeBoundaries(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, 
                        pcl::PointCloud<pcl::Boundary>::Ptr boundaries);

// SIFT关键点检测函数声明
pcl::PointCloud<pcl::PointXYZ>::Ptr detectSIFTKeypoints(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud);
pcl::PointCloud<pcl::PointXYZI>::Ptr convertToXYZI(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud);
void visualizeKeypoints(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, 
                       pcl::PointCloud<pcl::PointXYZ>::Ptr keypoints,
                       const std::string& method_name);
void analyzeKeypoints(pcl::PointCloud<pcl::PointXYZ>::Ptr keypoints, const std::string& method_name);

// 法向量估计函数
pcl::PointCloud<pcl::Normal>::Ptr estimateNormals(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud) {
    std::cout << "\n=== 法向量估计 ===" << std::endl;
    // 1. 创建法向量点云
    pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>());
    // 2. 创建法向量估计对象（两个参数 分别是：输入类型， 输出类型）， 可以理解为创建了一个法向量估计器。
    pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> ne;
    ne.setInputCloud(cloud);
    // 3. 创建KdTree用于邻域搜索
    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>());
    ne.setSearchMethod(tree);
    // 4. 设置邻域搜索半径 (根据点云密度调整)
    ne.setRadiusSearch(0.03);  // 3cm半径 
    // 5. 计算法向量
    ne.compute(*normals);
    // 6. 输出统计信息
    std::cout << "法向量数量: " << normals->size() << std::endl;
    // 7. 保存法向量到文件
    pcl::io::savePCDFileASCII("filters_res/normals.pcd", *normals);
    return normals;
}

// 曲率估计函数
pcl::PointCloud<pcl::PrincipalCurvatures>::Ptr estimateCurvatures(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud) {
    // 首先需要计算法向量（曲率估计需要法向量）
    pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>());
    pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> ne;
    ne.setInputCloud(cloud);
    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>());
    ne.setSearchMethod(tree);
    ne.setRadiusSearch(0.03);
    ne.compute(*normals);
    // 创建曲率估计对象
    pcl::PointCloud<pcl::PrincipalCurvatures>::Ptr curvatures(new pcl::PointCloud<pcl::PrincipalCurvatures>());
    pcl::PrincipalCurvaturesEstimation<pcl::PointXYZ, pcl::Normal, pcl::PrincipalCurvatures> pce;
    // 设置输入
    pce.setInputCloud(cloud);
    pce.setInputNormals(normals);
    pce.setSearchMethod(tree);
    pce.setRadiusSearch(0.03);
    // 计算曲率
    pce.compute(*curvatures);
    
    // 统计曲率信息
    int valid_curvatures = 0;
    float min_curvature = std::numeric_limits<float>::max();
    float max_curvature = std::numeric_limits<float>::lowest();
    float total_curvature = 0.0f;
    
    for (const auto& curvature : curvatures->points) {
        if (pcl::isFinite(curvature)) {
            valid_curvatures++;
            float mean_curvature = (curvature.pc1 + curvature.pc2) / 2.0f;
            min_curvature = std::min(min_curvature, mean_curvature);
            max_curvature = std::max(max_curvature, mean_curvature);
            total_curvature += mean_curvature;
        }
    }
    
    std::cout << "有效曲率数量: " << valid_curvatures << std::endl;
    std::cout << "曲率有效率: " << (float)valid_curvatures / curvatures->size() * 100 << "%" << std::endl;
    std::cout << "最小曲率: " << min_curvature << std::endl;
    std::cout << "最大曲率: " << max_curvature << std::endl;
    std::cout << "平均曲率: " << total_curvature / valid_curvatures << std::endl;
    
    // 6. 保存曲率到文件
    pcl::io::savePCDFileASCII("filters_res/curvatures.pcd", *curvatures);
    
    return curvatures;
}

// FPFH特征描述符计算
pcl::PointCloud<pcl::FPFHSignature33>::Ptr computeFPFH(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
                                                      pcl::PointCloud<pcl::Normal>::Ptr normals) {
    std::cout << "\n=== FPFH特征描述符计算 ===" << std::endl;
    
    pcl::PointCloud<pcl::FPFHSignature33>::Ptr fpfh_features(new pcl::PointCloud<pcl::FPFHSignature33>());
    
    pcl::FPFHEstimation<pcl::PointXYZ, pcl::Normal, pcl::FPFHSignature33> fpfh;
    fpfh.setInputCloud(cloud);
    fpfh.setInputNormals(normals);
    
    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>());
    fpfh.setSearchMethod(tree);
    
    fpfh.setRadiusSearch(0.05);  // 5cm搜索半径
    fpfh.compute(*fpfh_features);
    
    std::cout << "FPFH特征数量: " << fpfh_features->size() << std::endl;
    std::cout << "FPFH特征维度: 33" << std::endl;
    
    // 保存FPFH特征
    pcl::io::savePCDFileASCII("filters_res/fpfh_features.pcd", *fpfh_features);
    
    return fpfh_features;
}

// 特征描述符统计和分析
void analyzeFeatures(pcl::PointCloud<pcl::FPFHSignature33>::Ptr fpfh_features) {
    std::cout << "\n=== FPFH特征描述符分析 ===" << std::endl;
    
    // 分析FPFH特征
    int valid_fpfh = 0;
    for (const auto& feature : fpfh_features->points) {
        if (pcl::isFinite(feature)) {
            valid_fpfh++;
        }
    }
    std::cout << "FPFH有效特征: " << valid_fpfh << "/" << fpfh_features->size() 
              << " (" << (float)valid_fpfh / fpfh_features->size() * 100 << "%)" << std::endl;
    
    // 计算特征向量的统计信息
    if (valid_fpfh > 0) {
        std::vector<float> feature_means(33, 0.0f);
        std::vector<float> feature_stds(33, 0.0f);
        
        // 计算每个维度的均值
        for (const auto& feature : fpfh_features->points) {
            if (pcl::isFinite(feature)) {
                for (int i = 0; i < 33; i++) {
                    feature_means[i] += feature.histogram[i];
                }
            }
        }
        
        for (int i = 0; i < 33; i++) {
            feature_means[i] /= valid_fpfh;
        }
        
        // 计算每个维度的标准差
        for (const auto& feature : fpfh_features->points) {
            if (pcl::isFinite(feature)) {
                for (int i = 0; i < 33; i++) {
                    float diff = feature.histogram[i] - feature_means[i];
                    feature_stds[i] += diff * diff;
                }
            }
        }
        
        for (int i = 0; i < 33; i++) {
            feature_stds[i] = sqrt(feature_stds[i] / valid_fpfh);
        }
        
        std::cout << "特征向量统计信息:" << std::endl;
        std::cout << "维度\t均值\t\t标准差" << std::endl;
        for (int i = 0; i < 33; i++) {
            std::cout << i << "\t" << std::fixed << std::setprecision(4) 
                      << feature_means[i] << "\t\t" << feature_stds[i] << std::endl;
        }
    }
}

// 可视化函数
void visualizePointCloudWithNormals(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, 
                                   pcl::PointCloud<pcl::Normal>::Ptr normals) {
    
    pcl::visualization::PCLVisualizer viewer("Viewer");
    
    // 显示原始点云
    viewer.addPointCloud<pcl::PointXYZ>(cloud, "cloud");
    viewer.setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 2, "cloud");
    viewer.setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_COLOR, 0.5, 0.5, 0.5, "cloud");
    
    // 显示法向量 (每10个点显示一个法向量，避免过于密集)
    int step = std::max(1, (int)(cloud->size() / 1000));  // 最多显示1000个法向量
    for (size_t i = 0; i < cloud->size(); i += step) {
        if (pcl::isFinite(normals->points[i])) {
            pcl::PointXYZ pt = cloud->points[i];
            pcl::Normal normal = normals->points[i];
            
            // 法向量起点
            pcl::PointXYZ pt1(pt.x, pt.y, pt.z);
            // 法向量终点 (长度为0.01)
            pcl::PointXYZ pt2(pt.x + normal.normal_x * 0.01, 
                              pt.y + normal.normal_y * 0.01, 
                              pt.z + normal.normal_z * 0.01);
            
            std::string line_id = "normal_" + std::to_string(i);
            viewer.addLine(pt1, pt2, 1.0, 0.0, 0.0, line_id);  // 红色法向量
        }
    }
    
    viewer.addCoordinateSystem(0.1);
    viewer.setBackgroundColor(0.0, 0.0, 0.0);
    viewer.spin();
}

// 可视化点云和曲率（用颜色表示曲率大小）
void visualizePointCloudWithCurvatures(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud,
                                     pcl::PointCloud<pcl::PrincipalCurvatures>::Ptr curvatures) {
    
    pcl::visualization::PCLVisualizer viewer("Curvature Viewer");
    
    // 计算曲率范围用于颜色映射
    float min_curvature = std::numeric_limits<float>::max();
    float max_curvature = std::numeric_limits<float>::lowest();
    
    for (const auto& curvature : curvatures->points) {
        if (pcl::isFinite(curvature)) {
            float mean_curvature = (curvature.pc1 + curvature.pc2) / 2.0f;
            min_curvature = std::min(min_curvature, mean_curvature);
            max_curvature = std::max(max_curvature, mean_curvature);
        }
    }
    
    std::cout << "曲率范围: [" << min_curvature << ", " << max_curvature << "]" << std::endl;
    
    // 创建带颜色的点云
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored_cloud(new pcl::PointCloud<pcl::PointXYZRGB>());
    colored_cloud->width = cloud->width;
    colored_cloud->height = cloud->height;
    colored_cloud->is_dense = cloud->is_dense;
    
    for (size_t i = 0; i < cloud->points.size(); ++i) {
        pcl::PointXYZRGB colored_point;
        colored_point.x = cloud->points[i].x;
        colored_point.y = cloud->points[i].y;
        colored_point.z = cloud->points[i].z;
        
        if (pcl::isFinite(curvatures->points[i])) {
            // 计算平均曲率
            float mean_curvature = (curvatures->points[i].pc1 + curvatures->points[i].pc2) / 2.0f;
            
            // 将曲率映射到0-1范围
            float normalized_curvature = (mean_curvature - min_curvature) / (max_curvature - min_curvature);
            normalized_curvature = std::max(0.0f, std::min(1.0f, normalized_curvature));
            
            // 使用颜色映射：低曲率=蓝色，高曲率=红色
            colored_point.r = static_cast<uint8_t>(normalized_curvature * 255);
            colored_point.g = 0;
            colored_point.b = static_cast<uint8_t>((1.0f - normalized_curvature) * 255);
        } else {
            // 无效曲率用灰色表示
            colored_point.r = 128;
            colored_point.g = 128;
            colored_point.b = 128;
        }
        
        colored_cloud->points.push_back(colored_point);
    }
    
    // 显示带颜色的点云
    viewer.addPointCloud<pcl::PointXYZRGB>(colored_cloud, "colored_cloud");
    viewer.setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 3, "colored_cloud");
    
    // 添加颜色条说明
    viewer.addText("曲率可视化: 蓝色=低曲率, 红色=高曲率", 10, 10, 12, 1.0, 1.0, 1.0, "curvature_info");
    
    viewer.addCoordinateSystem(0.1);
    viewer.setBackgroundColor(0.0, 0.0, 0.0);
    viewer.spin();
}

int main() {
    
    std::filesystem::create_directories("filters_res");

    // 读取点云数据
    std::ifstream file("assets/dragon.xyz");
    if (!file.is_open()) {
        std::cerr << "错误: 无法打开文件 assets/dragon.xyz" << std::endl;
        return -1;
    }

    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);

    std::string line;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        PointXYZ point;
        if (iss >> point.x >> point.y >> point.z) {
            pcl::PointXYZ pcl_point;
            pcl_point.x = point.x;
            pcl_point.y = point.y;
            pcl_point.z = point.z;
            cloud->points.push_back(pcl_point);
        }
    }
    file.close();

    // 设置点云属性
    cloud->width = cloud->points.size();
    cloud->height = 1;
    cloud->is_dense = false;

    std::cout << "加载的点云数量: " << cloud->points.size() << std::endl;
    
    // 执行法向量估计
    pcl::PointCloud<pcl::Normal>::Ptr normals = estimateNormals(cloud);
    
    // 执行曲率估计
    pcl::PointCloud<pcl::PrincipalCurvatures>::Ptr curvatures = estimateCurvatures(cloud);
    
    // 计算FPFH特征描述符
    std::cout << "\n开始计算FPFH特征描述符..." << std::endl;
    pcl::PointCloud<pcl::FPFHSignature33>::Ptr fpfh_features = computeFPFH(cloud, normals);
    
    // 分析特征描述符
    analyzeFeatures(fpfh_features);
    
    // 边界检测
    std::cout << "\n开始边界检测..." << std::endl;
    pcl::PointCloud<pcl::Boundary>::Ptr boundaries = detectBoundaries(cloud, normals);
    
    // 可视化边界点云
    visualizeBoundaries(cloud, boundaries);
    
    // SIFT关键点检测
    std::cout << "\n开始SIFT关键点检测..." << std::endl;
    pcl::PointCloud<pcl::PointXYZ>::Ptr sift_keypoints = detectSIFTKeypoints(cloud);
    
    // 分析SIFT关键点
    analyzeKeypoints(sift_keypoints, "SIFT");
    
    // 可视化SIFT关键点
    visualizeKeypoints(cloud, sift_keypoints, "SIFT");
    
    // 可视化点云和法向量
    // visualizePointCloudWithNormals(cloud, normals);
    
    // 可视化点云和曲率
    // visualizePointCloudWithCurvatures(cloud, curvatures);

    return 0;
}

// 边界检测
pcl::PointCloud<pcl::Boundary>::Ptr detectBoundaries(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, 
                                                     pcl::PointCloud<pcl::Normal>::Ptr normals) {
    
    // 创建边界估计对象
    pcl::BoundaryEstimation<pcl::PointXYZ, pcl::Normal, pcl::Boundary> boundary_est;
    // 设置输入点云和法向量
    boundary_est.setInputCloud(cloud);
    boundary_est.setInputNormals(normals);
    // 设置搜索半径
    boundary_est.setRadiusSearch(0.02);  // 2cm搜索半径，更精细的边界检测
    // 设置角度阈值 (弧度)
    boundary_est.setAngleThreshold(M_PI / 6);  // 30度阈值，降低以检测更多边界
    // 计算边界
    pcl::PointCloud<pcl::Boundary>::Ptr boundaries(new pcl::PointCloud<pcl::Boundary>);
    boundary_est.compute(*boundaries);
    // 保存边界点云
    pcl::io::savePCDFileASCII("filters_res/boundaries.pcd", *boundaries);
    std::cout << "边界点云已保存到: filters_res/boundaries.pcd" << std::endl;
    
    return boundaries;
}


// 可视化边界点云
void visualizeBoundaries(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, 
                        pcl::PointCloud<pcl::Boundary>::Ptr boundaries) {
    std::cout << "\n=== 边界可视化 ===" << std::endl;
    
    // 创建可视化器
    pcl::visualization::PCLVisualizer viewer("边界检测结果");
    
    // 设置背景色
    viewer.setBackgroundColor(0, 0, 0);
    
    // 添加原始点云 (灰色)
    pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ> cloud_color(cloud, 128, 128, 128);
    viewer.addPointCloud<pcl::PointXYZ>(cloud, cloud_color, "original_cloud");
    viewer.setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 2, "original_cloud");
    
    // 提取边界点
    pcl::PointCloud<pcl::PointXYZ>::Ptr boundary_points(new pcl::PointCloud<pcl::PointXYZ>);
    for (size_t i = 0; i < cloud->size() && i < boundaries->size(); ++i) {
        if ((*boundaries)[i].boundary_point) {
            boundary_points->push_back((*cloud)[i]);
        }
    }
    
    if (!boundary_points->empty()) {
        // 添加边界点 (红色)
        pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ> boundary_color(boundary_points, 255, 0, 0);
        viewer.addPointCloud<pcl::PointXYZ>(boundary_points, boundary_color, "boundary_points");
        viewer.setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 4, "boundary_points");
    }
    // 添加坐标轴
    viewer.addCoordinateSystem(0.1);

    
    // 使用spin()方式显示点云，与法向量和曲率可视化保持一致
    viewer.spin();
}

// 将PointXYZ转换为PointXYZI（添加强度信息）
pcl::PointCloud<pcl::PointXYZI>::Ptr convertToXYZI(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud) {
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_xyzi(new pcl::PointCloud<pcl::PointXYZI>);
    cloud_xyzi->width = cloud->width;
    cloud_xyzi->height = cloud->height;
    cloud_xyzi->is_dense = cloud->is_dense;
    cloud_xyzi->points.reserve(cloud->points.size());
    
    // 计算点云中心用于强度计算
    Eigen::Vector4f centroid;
    pcl::compute3DCentroid(*cloud, centroid);
    
    for (const auto& point : cloud->points) {
        pcl::PointXYZI xyzi_point;
        xyzi_point.x = point.x;
        xyzi_point.y = point.y;
        xyzi_point.z = point.z;
        // 使用到中心的距离作为强度值
        float distance = sqrt(pow(point.x - centroid[0], 2) + 
                             pow(point.y - centroid[1], 2) + 
                             pow(point.z - centroid[2], 2));
        xyzi_point.intensity = distance;
        cloud_xyzi->points.push_back(xyzi_point);
    }
    
    return cloud_xyzi;
}

// SIFT关键点检测函数实现
pcl::PointCloud<pcl::PointXYZ>::Ptr detectSIFTKeypoints(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud) {
    // 将PointXYZ转换为PointXYZI（添加强度信息）
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud_xyzi = convertToXYZI(cloud);  
    // 创建SIFT关键点检测器
    pcl::SIFTKeypoint<pcl::PointXYZI, pcl::PointWithScale> sift;
    sift.setInputCloud(cloud_xyzi);
    // 创建KdTree用于邻域搜索
    pcl::search::KdTree<pcl::PointXYZI>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZI>());
    sift.setSearchMethod(tree);
    // 设置SIFT参数
    sift.setScales(0.01f, 3, 4);  // 最小尺度, 八度数量, 每八度的尺度数量
    sift.setMinimumContrast(0.001f);  // 最小对比度阈值
    // 检测关键点
    pcl::PointCloud<pcl::PointWithScale> keypoints_temp;
    sift.compute(keypoints_temp);
    // 转换关键点格式
    pcl::PointCloud<pcl::PointXYZ>::Ptr keypoints(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::copyPointCloud(keypoints_temp, *keypoints);
    // 保存关键点到文件
    return keypoints;
}

// 关键点可视化函数
void visualizeKeypoints(pcl::PointCloud<pcl::PointXYZ>::Ptr cloud, 
                       pcl::PointCloud<pcl::PointXYZ>::Ptr keypoints,
                       const std::string& method_name) {
    std::cout << "\n=== 关键点可视化 ===" << std::endl;
    std::cout << "正在显示 " << method_name << " 关键点..." << std::endl;
    
    // 创建可视化器
    pcl::visualization::PCLVisualizer viewer("Keypoints Visualization");
    viewer.setBackgroundColor(0, 0, 0);
    
    // 添加原始点云 (灰色)
    pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ> cloud_color(cloud, 128, 128, 128);
    viewer.addPointCloud<pcl::PointXYZ>(cloud, cloud_color, "original_cloud");
    viewer.setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 1, "original_cloud");
    
    if (!keypoints->empty()) {
        // 添加关键点 (红色)
        pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ> keypoint_color(keypoints, 255, 0, 0);
        viewer.addPointCloud<pcl::PointXYZ>(keypoints, keypoint_color, "keypoints");
        viewer.setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 6, "keypoints");
    }
    
    // 添加坐标轴
    viewer.addCoordinateSystem(0.1);
    
    // 设置窗口标题
    viewer.setWindowName(method_name + " Keypoints Detection");
    
    // 使用spin()方式显示点云
    viewer.spin();
}

// 关键点分析函数
void analyzeKeypoints(pcl::PointCloud<pcl::PointXYZ>::Ptr keypoints, const std::string& method_name) {
    std::cout << "\n=== " << method_name << " 关键点分析 ===" << std::endl;
    
    if (keypoints->empty()) {
        std::cout << "没有检测到关键点" << std::endl;
        return;
    }
    
    // 计算关键点分布统计
    float min_x = std::numeric_limits<float>::max();
    float max_x = std::numeric_limits<float>::lowest();
    float min_y = std::numeric_limits<float>::max();
    float max_y = std::numeric_limits<float>::lowest();
    float min_z = std::numeric_limits<float>::max();
    float max_z = std::numeric_limits<float>::lowest();
    
    for (const auto& point : keypoints->points) {
        min_x = std::min(min_x, point.x);
        max_x = std::max(max_x, point.x);
        min_y = std::min(min_y, point.y);
        max_y = std::max(max_y, point.y);
        min_z = std::min(min_z, point.z);
        max_z = std::max(max_z, point.z);
    }
    
    std::cout << "关键点数量: " << keypoints->size() << std::endl;
    std::cout << "X范围: [" << min_x << ", " << max_x << "]" << std::endl;
    std::cout << "Y范围: [" << min_y << ", " << max_y << "]" << std::endl;
    std::cout << "Z范围: [" << min_z << ", " << max_z << "]" << std::endl;
    
    // 计算关键点密度
    float volume = (max_x - min_x) * (max_y - min_y) * (max_z - min_z);
    if (volume > 0) {
        float density = keypoints->size() / volume;
        std::cout << "关键点密度: " << density << " 点/立方米" << std::endl;
    }
}