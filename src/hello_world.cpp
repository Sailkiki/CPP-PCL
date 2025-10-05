#include <iostream>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/io/ply_io.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <pcl/filters/passthrough.h>
#include <pcl/features/normal_3d.h>
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/common/transforms.h>
#include <pcl/search/kdtree.h>

int main()
{
    // 创建点云，其中 pcl::PointXYZ 是pcl中最基础的点类型， 包含xyz三个坐标
    // Create point cloud, where pcl::PointXYZ is the most basic point type in PCL, containing xyz coordinates
    // ::Ptr 是PCL库中定义的智能指针类型别名,用于自动内存管理，避免内存泄漏
    // ::Ptr is a smart pointer type alias defined in PCL library for automatic memory management, avoiding memory leaks
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    

    // 生成示例点云数据
    // Generate sample point cloud data
    for (int i = 0; i < 100; ++i) {
        for (int j = 0; j < 100; ++j) {
            pcl::PointXYZ point;
            point.x = i * 0.01f;
            point.y = j * 0.01f;
            point.z = sin(i * 0.1f) * cos(j * 0.1f) * 0.5f;
            cloud->points.push_back(point);
        }
    }
    
    // 设置点云属性 
    // Set point cloud properties
    cloud->width = cloud->points.size();
    cloud->height = 1;
    cloud->is_dense = true; //没有无效点 // No invalid points
    
    std::cout << "Original point cloud size: " << cloud->points.size() << " points" << std::endl;
    
    // 体素网格滤波 (降采样)
    // Voxel grid filtering (downsampling)
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_filtered(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::VoxelGrid<pcl::PointXYZ> voxel_filter; // VoxelGrid 是PCL中的体素网格滤波器类
    // VoxelGrid is the voxel grid filter class in PCL
    voxel_filter.setInputCloud(cloud); // 告诉滤波器 要处理哪个点云
    // Tell the filter which point cloud to process
    voxel_filter.setLeafSize(0.02f, 0.02f, 0.02f); // 设置体素大小 单位为m
    // Set voxel size in meters
    voxel_filter.filter(*cloud_filtered); // 执行滤波，并将结果保存在 cloud_filtered 中
    // Execute filtering and save results in cloud_filtered
    
    std::cout << "Point cloud size after voxel filtering: " << cloud_filtered->points.size() << " points" << std::endl;
    
    // 5. 统计离群点移除
    // Statistical outlier removal
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_outlier_removed(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::StatisticalOutlierRemoval<pcl::PointXYZ> sor; // 创建统计离群点移除器
    // Create statistical outlier remover
    sor.setInputCloud(cloud_filtered);
    sor.setMeanK(50); // 设置计算每个点统计特性时考虑的邻域点数
    // Set number of neighboring points to consider when computing statistical properties for each point
    sor.setStddevMulThresh(1.0); // 1.0表示距离平均值超过1个标准差的点被认为是离群点
    // 1.0 means points that are more than 1 standard deviation away from the mean are considered outliers
    sor.filter(*cloud_outlier_removed);
    
    std::cout << "Point cloud size after outlier removal: " << cloud_outlier_removed->points.size() << " points" << std::endl;
    
    // 直通滤波 (Z轴范围过滤)
    // Pass-through filtering (Z-axis range filtering)
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_passthrough(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PassThrough<pcl::PointXYZ> pass; // 创建直通滤波器
    // Create pass-through filter
    pass.setInputCloud(cloud_outlier_removed);
    pass.setFilterFieldName("z"); //表示按Z坐标过滤
    // Filter by Z coordinate
    pass.setFilterLimits(-0.5f, 0.5f); // 设置保留范围：Z坐标在 -0.5 到 0.5 之间的点
    // Set retention range: points with Z coordinates between -0.5 and 0.5
    pass.filter(*cloud_passthrough);
    
    std::cout << "Point cloud size after pass-through filtering: " << cloud_passthrough->points.size() << " points" << std::endl;
    
    // 计算法向量
    // Compute normals
    pcl::PointCloud<pcl::Normal>::Ptr normals(new pcl::PointCloud<pcl::Normal>);
    pcl::NormalEstimation<pcl::PointXYZ, pcl::Normal> ne; // 指定输入和输出类型<3D点云，法向量点云>
    // Specify input and output types <3D point cloud, normal vector point cloud>
    ne.setInputCloud(cloud_passthrough);
    pcl::search::KdTree<pcl::PointXYZ>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZ>()); // 设置使用KDTree进行搜索
    // Set to use KDTree for search
    ne.setSearchMethod(tree);
    ne.setRadiusSearch(0.03); // 找半径0.03m内的邻居
    // Find neighbors within radius of 0.03m
    ne.compute(*normals);
    
    std::cout << "Computed " << normals->points.size() << " normal vectors" << std::endl;
    
    // 点云变换 (平移和旋转)
    // Point cloud transformation (translation and rotation)
    Eigen::Matrix4f transform = Eigen::Matrix4f::Identity();
    float theta = M_PI / 4; // 45度旋转
    // 45 degree rotation
    transform(0, 0) = cos(theta);
    transform(0, 1) = -sin(theta);
    transform(1, 0) = sin(theta);
    transform(1, 1) = cos(theta);
    transform(0, 3) = 0.5; // X轴平移
    // X-axis translation
    transform(1, 3) = 0.5; // Y轴平移
    // Y-axis translation
    
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_transformed(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::transformPointCloud(*cloud_passthrough, *cloud_transformed, transform); // 执行点云变换
    // Execute point cloud transformation
    // pcl::io::savePCDFileASCII("output_cloud.pcd", *cloud_transformed); // 保存文件 (pcd格式)
    // Save file (PCD format)
    pcl::io::savePLYFileBinary("output_cloud.ply", *cloud_transformed);
    pcl::visualization::PCLVisualizer viewer("PCL Viewer");
    // PCL Point Cloud Viewer
    
    // 添加点云到查看器
    // Add point cloud to viewer
    viewer.addPointCloud<pcl::PointXYZ>(cloud_transformed, "cloud");
    viewer.setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 1, "cloud");
    viewer.setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_COLOR, 1.0, 0.0, 0.0, "cloud"); // 红色
    // Red color
    
    viewer.setBackgroundColor(0.0, 0.0, 0.0); 
    viewer.spin();
    
    return 0;
}