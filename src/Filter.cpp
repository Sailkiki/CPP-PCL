#include <iostream>
#include <filesystem>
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

// 自定义点类型，用于读取xyz格式文件
struct PointXYZ {
    float x, y, z;
};

int main() {
    // 创建输出目录
    std::filesystem::create_directories("filters_res");
    
    // 读取xyz格式的点云文件
    std::ifstream file("assets/dragon.xyz");

    // 定义一个存储点云的容器
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);

    // 读入点云
    std::string line;
    while (std::getline(file, line)) {  // 声明一个字符串变量 line 来存储文件的每一行
        std::istringstream iss(line); // 创建一个字符串流，用于解析当前行的内容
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
    

    cloud->width = cloud->points.size();
    cloud->height = 1;
    cloud->is_dense = false;
    pcl::io::savePCDFileASCII("assets/dragon.pcd", *cloud);

    std::cout << "原始点云包含 " << cloud->points.size() << " 个点" << std::endl;

    // 1. 体素网格滤波
    std::cout << "\n=== 1. 体素网格滤波 (VoxelGrid) ===" << std::endl;
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_voxel(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::VoxelGrid<pcl::PointXYZ> voxel_filter;
    voxel_filter.setInputCloud(cloud);
    voxel_filter.setLeafSize(0.01f, 0.01f, 0.01f); // 1cm的体素大小
    voxel_filter.filter(*cloud_voxel);
    std::cout << "体素滤波后点云包含 " << cloud_voxel->points.size() << " 个点" << std::endl;
    pcl::io::savePCDFileASCII("filters_res/voxel_filtered.pcd", *cloud_voxel);


    // 2. 统计离群点移除
    std::cout << "\n=== 2. 统计离群点移除 (StatisticalOutlierRemoval) ===" << std::endl;
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_statistical(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::StatisticalOutlierRemoval<pcl::PointXYZ> statistical_filter;
    statistical_filter.setInputCloud(cloud);
    statistical_filter.setMeanK(50);        // 考虑每个点的50个邻居
    statistical_filter.setStddevMulThresh(1.0); // 标准差倍数阈值
    statistical_filter.filter(*cloud_statistical);
    std::cout << "统计滤波后点云包含 " << cloud_statistical->points.size() << " 个点" << std::endl
    pcl::io::savePCDFileASCII("filters_res/statistical_filtered.pcd", *cloud_statistical);

    // 3. 半径离群点移除 (RadiusOutlierRemoval)
    std::cout << "\n=== 3. 半径离群点移除 (RadiusOutlierRemoval) ===" << std::endl;
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_radius(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::RadiusOutlierRemoval<pcl::PointXYZ> radius_filter;
    radius_filter.setInputCloud(cloud);
    radius_filter.setRadiusSearch(0.05);    // 搜索半径5cm
    radius_filter.setMinNeighborsInRadius(10); // 半径内最少邻居数
    radius_filter.filter(*cloud_radius);
    std::cout << "半径滤波后点云包含 " << cloud_radius->points.size() << " 个点" << std::endl;
    pcl::io::savePCDFileASCII("filters_res/radius_filtered.pcd", *cloud_radius);

    // 4. 直通滤波 (PassThrough) - 按Z轴范围过滤
    std::cout << "\n=== 4. 直通滤波 (PassThrough) ===" << std::endl;
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_passthrough(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PassThrough<pcl::PointXYZ> pass_filter;
    pass_filter.setInputCloud(cloud);
    pass_filter.setFilterFieldName("z");
    pass_filter.setFilterLimits(-0.5, 0.5); // Z轴范围过滤
    pass_filter.setNegative(false); 
    pass_filter.filter(*cloud_passthrough); // 正向过滤，保留范围内的点， 否则true就是保留范围外的点。
    std::cout << "直通滤波后点云包含 " << cloud_passthrough->points.size() << " 个点" << std::endl;
    pcl::io::savePCDFileASCII("filters_res/passthrough_filtered.pcd", *cloud_passthrough);

    // 5. 条件滤波 (ConditionalRemoval) - 基于条件的点移除
    std::cout << "\n=== 5. 条件滤波 (ConditionalRemoval) ===" << std::endl;
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_conditional(new pcl::PointCloud<pcl::PointXYZ>);
    
    // 创建条件：保留距离原点一定范围内的点
    pcl::ConditionAnd<pcl::PointXYZ>::Ptr range_condition(new pcl::ConditionAnd<pcl::PointXYZ>());
    range_condition->addComparison(pcl::FieldComparison<pcl::PointXYZ>::ConstPtr(
        new pcl::FieldComparison<pcl::PointXYZ>("x", pcl::ComparisonOps::GT, -0.3)));
    range_condition->addComparison(pcl::FieldComparison<pcl::PointXYZ>::ConstPtr(
        new pcl::FieldComparison<pcl::PointXYZ>("x", pcl::ComparisonOps::LT, 0.3)));
    range_condition->addComparison(pcl::FieldComparison<pcl::PointXYZ>::ConstPtr(
        new pcl::FieldComparison<pcl::PointXYZ>("y", pcl::ComparisonOps::GT, -0.3)));
    range_condition->addComparison(pcl::FieldComparison<pcl::PointXYZ>::ConstPtr(
        new pcl::FieldComparison<pcl::PointXYZ>("y", pcl::ComparisonOps::LT, 0.3)));
    
    pcl::ConditionalRemoval<pcl::PointXYZ> conditional_filter;
    conditional_filter.setCondition(range_condition);
    conditional_filter.setInputCloud(cloud);
    conditional_filter.setKeepOrganized(false);
    conditional_filter.filter(*cloud_conditional);
    std::cout << "条件滤波后点云包含 " << cloud_conditional->points.size() << " 个点" << std::endl;
    pcl::io::savePCDFileASCII("filters_res/conditional_filtered.pcd", *cloud_conditional);

    // 6. 近似体素网格滤波 (ApproximateVoxelGrid) - 更快的降采样
    std::cout << "\n=== 6. 近似体素网格滤波 (ApproximateVoxelGrid) ===" << std::endl;
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_approx_voxel(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::ApproximateVoxelGrid<pcl::PointXYZ> approx_voxel_filter;
    approx_voxel_filter.setInputCloud(cloud);
    approx_voxel_filter.setLeafSize(0.02f, 0.02f, 0.02f); // 2cm的体素大小
    approx_voxel_filter.filter(*cloud_approx_voxel);
    std::cout << "近似体素滤波后点云包含 " << cloud_approx_voxel->points.size() << " 个点" << std::endl;
    pcl::io::savePCDFileASCII("filters_res/approx_voxel_filtered.pcd", *cloud_approx_voxel);

    // 7. 随机采样 (RandomSample) - 随机选择指定数量的点
    std::cout << "\n=== 7. 随机采样 (RandomSample) ===" << std::endl;
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_random(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::RandomSample<pcl::PointXYZ> random_filter;
    random_filter.setInputCloud(cloud);
    random_filter.setSample(5000); // 随机选择5000个点
    random_filter.filter(*cloud_random);
    std::cout << "随机采样后点云包含 " << cloud_random->points.size() << " 个点" << std::endl;
    pcl::io::savePCDFileASCII("filters_res/random_sampled.pcd", *cloud_random);

    // 8. 均匀采样 (UniformSampling) - 基于半径的均匀采样
    std::cout << "\n=== 8. 均匀采样 (UniformSampling) ===" << std::endl;
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_uniform(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::UniformSampling<pcl::PointXYZ> uniform_filter;
    uniform_filter.setInputCloud(cloud);
    uniform_filter.setRadiusSearch(0.03); // 3cm的采样半径
    uniform_filter.filter(*cloud_uniform);
    std::cout << "均匀采样后点云包含 " << cloud_uniform->points.size() << " 个点" << std::endl;
    pcl::io::savePCDFileASCII("filters_res/uniform_sampled.pcd", *cloud_uniform);

    // 9. 组合滤波示例：先体素滤波，再统计离群点移除
    std::cout << "\n=== 9. 组合滤波示例 ===" << std::endl;
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_combined(new pcl::PointCloud<pcl::PointXYZ>);
    
    // 第一步：体素滤波降采样
    pcl::VoxelGrid<pcl::PointXYZ> voxel_filter2;
    voxel_filter2.setInputCloud(cloud);
    voxel_filter2.setLeafSize(0.005f, 0.005f, 0.005f);
    voxel_filter2.filter(*cloud_combined);
    
    // 第二步：统计离群点移除
    pcl::StatisticalOutlierRemoval<pcl::PointXYZ> statistical_filter2;
    statistical_filter2.setInputCloud(cloud_combined);
    statistical_filter2.setMeanK(20);
    statistical_filter2.setStddevMulThresh(0.5);
    statistical_filter2.filter(*cloud_combined);
    
    std::cout << "组合滤波后点云包含 " << cloud_combined->points.size() << " 个点" << std::endl;
    
    // 保存组合滤波结果
    pcl::io::savePCDFileASCII("filters_res/combined_filtered.pcd", *cloud_combined);

    // 10. 计算点云边界框
    std::cout << "\n=== 10. 点云边界框信息 ===" << std::endl;
    pcl::PointXYZ min_pt, max_pt;
    pcl::getMinMax3D(*cloud, min_pt, max_pt);
    std::cout << "点云边界框:" << std::endl;
    std::cout << "  最小点: (" << min_pt.x << ", " << min_pt.y << ", " << min_pt.z << ")" << std::endl;
    std::cout << "  最大点: (" << max_pt.x << ", " << max_pt.y << ", " << max_pt.z << ")" << std::endl;
    std::cout << "  尺寸: " << (max_pt.x - min_pt.x) << " x " 
              << (max_pt.y - min_pt.y) << " x " << (max_pt.z - min_pt.z) << std::endl;

    std::cout << "\n所有滤波结果已保存到 filters_res 目录下的PCD文件！" << std::endl;
    std::cout << "可以使用PCL Viewer查看结果：" << std::endl;
    std::cout << "pcl_viewer filters_res/voxel_filtered.pcd" << std::endl;
    std::cout << "pcl_viewer filters_res/statistical_filtered.pcd" << std::endl;
    std::cout << "pcl_viewer filters_res/radius_filtered.pcd" << std::endl;
    std::cout << "pcl_viewer filters_res/passthrough_filtered.pcd" << std::endl;
    std::cout << "pcl_viewer filters_res/conditional_filtered.pcd" << std::endl;
    std::cout << "pcl_viewer filters_res/approx_voxel_filtered.pcd" << std::endl;
    std::cout << "pcl_viewer filters_res/random_sampled.pcd" << std::endl;
    std::cout << "pcl_viewer filters_res/uniform_sampled.pcd" << std::endl;
    std::cout << "pcl_viewer filters_res/combined_filtered.pcd" << std::endl;

    return 0;
}
