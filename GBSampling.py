# _*_coding:utf-8 _*_
# @Time    :2019/8/12 10:33
# @Author  :mrgui
# @FileName: GBS.py
# @Software: PyCharm


import numpy
import time
from sklearn.cluster.k_means_ import k_means
from sklearn.neighbors import NearestNeighbors


class GranularBall:
    """class of the granular ball"""

    def __init__(self, data):
        """
        :param data: type: numpy.array    Labeled data set, the first column is the class label,
        and each column in the back corresponds to a feature
        """
        self.data = data
        self.data_no_label = data[:, 1:]
        self.num, self.dim = self.data_no_label.shape
        self.label, self.purity = self.__get_label_and_purity()

    def __calculate_center_and_radius(self):
        self.center = self.data_no_label.mean(0)  # Center point of a granular ball
        self.radius = numpy.mean((((self.data_no_label - self.center) ** 2).sum(axis=1) ** 0.5))
        # Radius of a granular ball:  max or numpy.mean

    def __get_label_and_purity(self):
        """Calculate the class and purity of the granular ball"""
        num_positive = sum(self.data[:, 0] == 1)
        num_negative = sum(self.data[:, 0] == 0)
        purity = max(num_positive, num_negative) / self.num if self.num else 1.0
        if num_positive >= num_negative:
            label = 1
        else:
            label = 0
        return label, purity

    def get_data(self, sampling_method):
        """Calculate granular ball's alternative samples, which contains 2d+1 points"""
        self.__calculate_center_and_radius()

        if self.num <= 2 * self.dim + 1:
            # If the number of samples is not greater than 2d+1, use the original data directly.
            return self.data
        data = numpy.empty((self.dim * 2 + 1, self.dim + 1))
        data[:, 0] = self.label
        data[:, 1:] = self.center
        for i in range(self.dim):
            data[i * 2 + 1, i + 1] = data[i * 2 + 1, i + 1] + self.radius
            data[i * 2 + 2, i + 1] = data[i * 2 + 2, i + 1] - self.radius

        assert sampling_method in ('sampling', 'generate')

        if sampling_method == 'sampling':
            data_eq_label = self.data[self.data[:, 0] == self.label, 1:]
            neighbors = NearestNeighbors(n_neighbors=1).fit(data_eq_label)
            nn_array = neighbors.kneighbors(data[:, 1:])[1]

            for i in range(data.shape[0]):
                data[i, 1:] = data_eq_label[nn_array[i, 0]]
        elif sampling_method == 'generate':
            pass

        return data

    @staticmethod  # 静态方法 类或实例均可调用
    def _distances(data, p):
        return ((data - p) ** 2).sum(axis=1) ** 0.5

    def split_into_2balls(self, splitting_method):
        """
        The division of the granular balls
        :param splitting_method:
        :return: two divided granular ball
        """
        assert splitting_method in ('2-means', 'easy_split', 'center_split', 'center_means')

        label_cluster = None
        if splitting_method == '2-means':
            # centers = kmc2.kmc2(self.data_no_label, 2)  # Use the kmc2 algorithm to obtain the initial center point
            # and accelerate the k-means algorithm.  This line can be omitted to use the original k-means.
            label_cluster = k_means(X=self.data_no_label, n_clusters=2, random_state=5)[1]

        elif splitting_method == 'easy_split':
            # 用划分的方式寻找划分中心点 p_left 和 p_right
            center = self.data_no_label.mean(0)
            distances_to_center = self._distances(self.data_no_label, center)
            p_left = self.data_no_label[numpy.argmax(distances_to_center), :]
            distances_to_p_left = self._distances(self.data_no_label, p_left)
            p_right = self.data_no_label[numpy.argmax(distances_to_p_left), :]
            distances_to_p_right = self._distances(self.data_no_label, p_right)

            relative_distances = distances_to_p_left - distances_to_p_right
            label_cluster = numpy.array(list(map(lambda x: 0 if x <= 0 else 1, relative_distances)))

        elif splitting_method == 'center_split':
            # 采用正、负类中心作为 p_left 和 p_right
            p_left = self.data[self.data[:, 0] == 1, 1:].mean(0)
            p_right = self.data[self.data[:, 0] == 0, 1:].mean(0)
            distances_to_p_left = self._distances(self.data_no_label, p_left)
            distances_to_p_right = self._distances(self.data_no_label, p_right)

            relative_distances = distances_to_p_left - distances_to_p_right
            label_cluster = numpy.array(list(map(lambda x: 0 if x <= 0 else 1, relative_distances)))

        elif splitting_method == 'center_means':
            # 采用正负类中心作为k-means的初始中心点
            p_left = self.data[self.data[:, 0] == 1, 1:].mean(0)
            p_right = self.data[self.data[:, 0] == 0, 1:].mean(0)
            centers = numpy.vstack([p_left, p_right])
            label_cluster = k_means(X=self.data_no_label, n_clusters=2, init=centers, n_init=1)[1]

        if sum(label_cluster == 0) and sum(label_cluster == 1):
            ball1 = GranularBall(self.data[label_cluster == 0, :])
            ball2 = GranularBall(self.data[label_cluster == 1, :])
        else:
            ball1 = GranularBall(self.data[self.data[:, 0] == 1, :])
            ball2 = GranularBall(self.data[self.data[:, 0] == 0, :])
            # print(' 数据集中有至少两个这样的点：他们所有属性相同，但标签不同。')  # todo:
        return ball1, ball2


class GranularBallSampling:
    def __init__(self, data, purities, splitting_method='center_means', sampling_method='sampling'):
        """
        :param data: Labeled data set to be sampled.
        :param purities: 0.5到1之间的数，或者元素为0.5到1之间的可迭代对象
        :param splitting_method:  4 ways of granular_balls splitting: '2-means', 'easy_split', 'center_split', 'center_means'
        :param sampling_method:
                'sampling': replace the generated data with the point in the original data closest to generated data.
                'generate': use of generated data.
        """
        self.purities = self.__get_purities(purities)
        self.splitting_method = splitting_method
        self.sampling_method = sampling_method

        self.now_purity = 0
        self.granular_balls = [GranularBall(data)]

        self.__splitting_balls()

    def get_centers_and_radiuses(self):
        centers = []
        radiuses = []
        ball_labels = []
        for ball in self.granular_balls:
            centers.append(ball.center)
            radiuses.append(ball.radius)
            ball_labels.append(ball.label)
        return centers, radiuses, ball_labels

    @staticmethod
    def __get_purities(purities):
        """
        purities 转化为元组
        """
        purities = tuple([purities]) if isinstance(purities, float) or isinstance(purities, int) else tuple(purities)
        return purities

    def ball_to_data(self):
        """
        :return: a new data set constructed by all granular balls
        """
        list_data = []
        for ball in self.granular_balls:
            list_data.append(ball.get_data(sampling_method=self.sampling_method))
        new_data = numpy.vstack(list_data)
        numpy.random.seed(1)
        numpy.random.shuffle(new_data)
        return new_data

    def splitting_balls_to_large_than_the_purity(self, purity, ball_num=0):
        """ if ball_num == 0: Do not limit the number of balls"""
        if purity < self.now_purity:
            print('the \'now_purity\' is larger than \'purity\', so no splitting is done!')
            return
        self.now_purity = purity
        ll = len(self.granular_balls)
        i = 0
        while i < ll and (ball_num == 0 or ll < ball_num):
            # When the condition is met, the ball is divided into two; until all the balls are no longer split.
            if self.granular_balls[i].purity < purity \
                    and self.granular_balls[i].num > 2 * self.granular_balls[i].dim + 1:
                this_ball = self.granular_balls.pop(i)
                new_balls = this_ball.split_into_2balls(splitting_method=self.splitting_method)
                self.granular_balls.extend(new_balls)
                ll += 1
            else:
                i += 1
        return

    def __splitting_balls_to_best_purity(self):
        pass  # todo

    def __splitting_balls(self):
        assert len(self.purities) == 1  # todo:
        if len(self.purities) == 1:
            self.splitting_balls_to_large_than_the_purity(self.purities[0])
        else:
            self.__splitting_balls_to_best_purity()


def test():
    """
    This function is a test function and can be deleted.
    """
    from experiment_utils import load_2classes_data, plot_data_and_balls
    data = load_2classes_data('fourclass', proportion=(1, 0))[0]
    plot_data_and_balls(data, data)

    data_sampling = GranularBallSampling(data, purities=0.95).ball_to_data()  # GBS

    plot_data_and_balls(data_sampling, data_sampling)


if __name__ == '__main__':
    test()
