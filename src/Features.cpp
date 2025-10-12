#include <iostream>
#include <filesystem>
#include <fstream>
#include <sstream>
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
#include <pcl/visualization/pcl_visualizer.h>
#include <pcl/search/kdtree.h>


struct PointXYZ {
    float x, y, z;
};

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
    
    // 可视化点云和法向量
    visualizePointCloudWithNormals(cloud, normals);

    return 0;
}